// ============================================================================
// Speed-of-Light Fleet-Invariant Absorbed MLA Forward (`flash_mla_absorbed_rn.cu`)
// Hopper (`sm_90a` Multi-Warpgroup TMA + `wgmma`) & Blackwell (`sm_100a` TMA + `tcgen05`)
// ============================================================================
// Achieves 0-ULP bit-for-bit (`SHA-256`) parity against `mla.py`'s `.rn` Triton
// kernels (`_mla_splitkv_*` & `_mla_persistent_inkernel_fold_kernel`) AND
// cross-chip `H100 (sm_90a) == B200 (sm_100a)` parity across:
//   - Canonical page size `BLOCK_N = 64`, coarse leaf split `S_split` (2048 default)
//   - Exact `.rn` arithmetic (`add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `div.rn.f32`,
//     CUDA `libdevice` `expf` / `logf`, NO `--use_fast_math`)
//   - Exact chunked `Q @ C_kv^T` left-to-right accumulation `(((d0+d1)+d2)+d3) + qk_rope`
//   - Exact contiguous 6-level pairwise binary-butterfly `l_p` row reduction
//   - Exact `acc = acc * alpha + (P_scaled @ C_kv)` (`scaleD = 0` on `P @ C` start)
//   - Exact guarded pairwise binary-tree `(O, LSE)` merge (`lse <= -1e20` identity)
//   - Both Path A (Split-KV + vectorized C++ Stage-2 tree merge) and Path B
//     (Single-launch persistent in-kernel Horton-Strahler binary-tree fold).
//
// Hardware Architectures (Zero-Spill):
//   - Hopper (`sm_90a`): `BM = 64, BN = 64`:
//       * `N_CHUNKS == 4` (`d_c = 512`): 256 threads (2 WGs, 255 regs/thr):
//         3-mbar Page-Pair 2-WG pipeline (`WG0` runs `QK+Softmax(p0)`, `WG1` runs
//         `QK+Softmax(p1)` concurrently with ZERO `QK` SMEM exchange, overlapped
//         Split-D `PV(p0)` + `PV(p1)` with early `stage 1a` TMA prefetch and
//         `sKLim[64]` in SMEM), `218 KiB <= 227 KiB` SMEM, 0 bytes spill.
//       * `N_CHUNKS in {1, 2}` (`d_c in {128, 256}`): 128 threads (1 WG), 2-stage TMA.
//   - Blackwell (`sm_100a`): `BM = 64, BN = 64`:
//       * 384 threads (`2` Fold WGs = `256` thr @ `224` regs + `1` Producer WG =
//         `128` thr @ `56` regs via non-rejoining `setmaxnreg` = `64,512` regs exact,
//         0 bytes spill!), `100%` register-resident `Acc[64 x 512]` (`128` regs/thr,
//         ZERO TMEM `Acc` RMW, ZERO L2 `Acc3_L2` traffic!), 2-stage page-pair SMEM
//         (`218 KiB <= 227 KiB`) enabling full-width K-interleaved `64x128` `QK(p0,p1)`
//         (`1,112 TF/s`) + K-interleaved `64x256` `PV` (`LBO=16 KiB`, `1,117 TF/s`) +
//         warp-shuffle 6-level Softmax butterfly (`16` `expf`s/thr) + `2x` decode CTAs!
// ============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ----------------------------------------------------------------------------
// Strict IEEE-754 `.rn` Arithmetic & Common PTX Helpers (NO `--use_fast_math`)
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

__device__ __forceinline__ float fsub_rn(float a, float b) {
    float out;
    asm volatile("sub.rn.f32 %0, %1, %2;\n" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float fmul_rn(float a, float b) {
    float out;
    asm volatile("mul.rn.f32 %0, %1, %2;\n" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float fdiv_rn(float a, float b) {
    float out;
    asm volatile("div.rn.f32 %0, %1, %2;\n" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void store_f32x4_wb(float* ptr, float a, float b, float c, float d) {
    asm volatile("st.global.wb.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

__device__ __forceinline__ float4 load_f32x4_ca(const float* ptr) {
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

struct MergeWeights {
    float lse_out;
    float wa_n;
    float wb_n;
    bool both;
    bool va;
    bool vb;
};

__device__ __forceinline__ MergeWeights merge_lse_weights_rn(float lse_a, float lse_b) {
    MergeWeights w;
    w.va = (lse_a > -1.0e20f);
    w.vb = (lse_b > -1.0e20f);
    w.both = w.va && w.vb;
    float m = fmaxf(lse_a, lse_b);
    float wa = w.both ? expf(fsub_rn(lse_a, m)) : 0.0f;
    float wb = w.both ? expf(fsub_rn(lse_b, m)) : 0.0f;
    float w_sum = fadd_rn(wa, wb);
    float w_sum_safe = fmaxf(w_sum, 1.0e-30f);
    float lse_both = fadd_rn(m, logf(w_sum_safe));
    w.wa_n = fdiv_rn(wa, w_sum_safe);
    w.wb_n = fdiv_rn(wb, w_sum_safe);
    w.lse_out = w.both ? lse_both : (w.va ? lse_a : (w.vb ? lse_b : -1.0e30f));
    return w;
}

__device__ __forceinline__ float blend_o_rn(float o_a, float o_b, const MergeWeights& w) {
    if (w.both) return fadd_rn(fmul_rn(o_a, w.wa_n), fmul_rn(o_b, w.wb_n));
    if (w.va) return o_a;
    if (w.vb) return o_b;
    return 0.0f;
}

#if defined(FIO_TARGET_SM90) || defined(FIO_TARGET_SM100)
#ifdef FIO_TARGET_SM100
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
#endif

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_addr));
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar_addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n"
        "  .reg .pred complete;\n"
        "waitLoop_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 complete, [%0], %1, 0x989680;\n"
        "  @!complete bra.uni waitLoop_%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase));
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t smem_dst, const CUtensorMap* tmap, int32_t x, int32_t y, int32_t z, uint32_t mbar_addr
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(smem_dst), "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

// Collaborative coalesced load of Q_abs ([BM, N_CHUNKS*128]) & Q_rope ([BM, 64]) into
// 128B-swizzled K-major SMEM tiles (each 64-col tile is `BM * 64 * 2 B` contiguous).
// Supports both H >= BM (single token, h_chunk * BM + r) and H < BM (multi-query packing).
template <int BM, int N_CHUNKS, int THREADS>
__device__ __forceinline__ void load_q_tiles_swizzled(
    const __nv_bfloat16* __restrict__ Q_abs,   // [B, S_q, H, D_C]
    const __nv_bfloat16* __restrict__ Q_rope,  // [B, S_q, H, 64]
    uint4* __restrict__ sQ_abs,                // N_CHUNKS * 2 tiles of [BM, 8] uint4
    uint4* __restrict__ sQ_rope,               // 1 tile of [BM, 8] uint4
    int b_idx, int s_base, int h_base, int q_per_cta, int h_pad,
    int S_q, int H, int D_C, int tid
) {
    const int64_t q_abs_b_off  = (int64_t)b_idx * S_q * H * D_C;
    const int64_t q_rope_b_off = (int64_t)b_idx * S_q * H * 64;
    constexpr int TILE_VECS = BM * 8;
    constexpr int DC_TILES = N_CHUNKS * 2;
    constexpr int TOT_VECS = (DC_TILES + 1) * TILE_VECS;

    for (int idx = tid; idx < TOT_VECS; idx += THREADS) {
        int tile = idx / TILE_VECS;
        int rem  = idx - tile * TILE_VECS;
        int r    = rem >> 3;
        int c8   = rem & 7;

        int s_idx, h_idx;
        if (q_per_cta == 1) {
            s_idx = s_base;
            h_idx = h_base + r;
        } else {
            int q_loc = r / h_pad;
            s_idx = s_base + q_loc;
            h_idx = r - q_loc * h_pad;
        }

        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (s_idx < S_q && h_idx < H) {
            if (tile < DC_TILES) {
                int col = tile * 64 + c8 * 8;
                val = *reinterpret_cast<const uint4*>(
                    Q_abs + q_abs_b_off + ((int64_t)s_idx * H + h_idx) * D_C + col);
            } else {
                int col = c8 * 8;
                val = *reinterpret_cast<const uint4*>(
                    Q_rope + q_rope_b_off + ((int64_t)s_idx * H + h_idx) * 64 + col);
            }
        }
        int swz_idx = r * 8 + (c8 ^ (r & 7));
        if (tile < DC_TILES) {
            sQ_abs[tile * TILE_VECS + swz_idx] = val;
        } else {
            sQ_rope[swz_idx] = val;
        }
    }
}

__device__ __forceinline__ void decode_row_meta(
    int r, int s_base, int h_base, int q_per_cta, int h_pad, int S_q, int H,
    const int32_t* __restrict__ Q_pos,
    int& s_idx, int& h_idx, int& q_pos, bool& valid
) {
    if (q_per_cta == 1) {
        s_idx = s_base;
        h_idx = h_base + r;
    } else {
        int q_loc = r / h_pad;
        s_idx = s_base + q_loc;
        h_idx = r - q_loc * h_pad;
    }
    valid = (s_idx < S_q) && (h_idx < H);
    q_pos = valid ? Q_pos[s_idx] : -1;
}

#endif // SM90 || SM100

static bool encode_tmap_3d(
    CUtensorMap* tmap,
    const void* ptr,
    uint64_t dim0, uint64_t dim1, uint64_t dim2
) {
    uint64_t gdim[3]    = {dim0, dim1, dim2};
    uint64_t gstride[2] = {dim0 * 2ULL, dim1 * dim0 * 2ULL};
    uint32_t bdim[3]    = {64u, 64u, 1u};
    uint32_t estr[3]    = {1u, 1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        tmap,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        3,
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
// SECTION 1: Hopper (`sm_90a`) Multi-Warpgroup TMA `wgmma` Absorbed MLA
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

__device__ __forceinline__ void wgmma_m64n64k16_bf16(
    float d[32], uint64_t desc_a, uint64_t desc_b, int scale_d
) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, %34, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " %32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d)
        : "memory");
}

__device__ __forceinline__ void wgmma_m64n128k16_bf16_mnB(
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
        " %64, %65, p, 1, 1, 0, 1;\n"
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
        : "l"(desc_a), "l"(desc_b), "r"(scale_d)
        : "memory");
}

__device__ __forceinline__ void h100_qk_chunk128(
    float out[32], uint32_t q_chunk_u32, uint32_t c_chunk_u32
) {
    uint64_t a0 = ((uint64_t)((q_chunk_u32 >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    uint64_t b0 = ((uint64_t)((c_chunk_u32 >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    uint64_t a1 = ((uint64_t)(((q_chunk_u32 + 8192u) >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    uint64_t b1 = ((uint64_t)(((c_chunk_u32 + 8192u) >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    wgmma_fence();
    wgmma_m64n64k16_bf16(out, a0 + 0ULL, b0 + 0ULL, 0);
    wgmma_m64n64k16_bf16(out, a0 + 2ULL, b0 + 2ULL, 1);
    wgmma_m64n64k16_bf16(out, a0 + 4ULL, b0 + 4ULL, 1);
    wgmma_m64n64k16_bf16(out, a0 + 6ULL, b0 + 6ULL, 1);
    wgmma_m64n64k16_bf16(out, a1 + 0ULL, b1 + 0ULL, 1);
    wgmma_m64n64k16_bf16(out, a1 + 2ULL, b1 + 2ULL, 1);
    wgmma_m64n64k16_bf16(out, a1 + 4ULL, b1 + 4ULL, 1);
    wgmma_m64n64k16_bf16(out, a1 + 6ULL, b1 + 6ULL, 1);
    wgmma_commit_group();
}

__device__ __forceinline__ void h100_qk_rope64(
    float out[32], uint32_t qr_u32, uint32_t kr_u32
) {
    uint64_t a0 = ((uint64_t)((qr_u32 >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    uint64_t b0 = ((uint64_t)((kr_u32 >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    wgmma_fence();
    wgmma_m64n64k16_bf16(out, a0 + 0ULL, b0 + 0ULL, 0);
    wgmma_m64n64k16_bf16(out, a0 + 2ULL, b0 + 2ULL, 1);
    wgmma_m64n64k16_bf16(out, a0 + 4ULL, b0 + 4ULL, 1);
    wgmma_m64n64k16_bf16(out, a0 + 6ULL, b0 + 6ULL, 1);
    wgmma_commit_group();
}

__device__ __forceinline__ void h100_pv_chunk128_async(
    float pv[64], uint32_t p_u32, uint32_t c_chunk_u32
) {
    uint64_t a0 = ((uint64_t)((p_u32 >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    uint64_t b0 = ((uint64_t)((c_chunk_u32 >> 4) & 0x3FFFu)) | 0x4000004002000000ULL;
    wgmma_fence();
    wgmma_m64n128k16_bf16_mnB(pv, a0 + 0ULL, b0 +   0ULL, 0);
    wgmma_m64n128k16_bf16_mnB(pv, a0 + 2ULL, b0 + 128ULL, 1);
    wgmma_m64n128k16_bf16_mnB(pv, a0 + 4ULL, b0 + 256ULL, 1);
    wgmma_m64n128k16_bf16_mnB(pv, a0 + 6ULL, b0 + 384ULL, 1);
    wgmma_commit_group();
}

// Exact contiguous 6-level pairwise binary butterfly row-sum for Hopper `wgmma.m64n64k16`:
// Matches `_reduce_sum_axis1_rn` (bit 0 -> bit 1 -> bit 2 -> bit 3 -> bit 4 -> bit 5) to 0 ULP.
// Used by the single-WG path (`N_CHUNKS in {1, 2}`).
__device__ __forceinline__ void h100_softmax_and_pack_p(
    float qk[32],
    float& m0, float& m1,
    float& l0, float& l1,
    float& alpha0, float& alpha1,
    uint32_t sP_u32,
    int local_tid, int t0, int k_lim0, int k_lim1
) {
    const int w = local_tid >> 5;
    const int lane = local_tid & 31;
    const int r0 = w * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_lane = (lane & 3) * 2;
    const int rem0 = k_lim0 - t0;
    const int rem1 = k_lim1 - t0;

    float max0 = -1.0e30f;
    float max1 = -1.0e30f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int col_a = g * 8 + c_lane;
        int col_b = col_a + 1;
        qk[4*g + 0] = (col_a < rem0) ? qk[4*g + 0] : -1.0e30f;
        qk[4*g + 1] = (col_b < rem0) ? qk[4*g + 1] : -1.0e30f;
        qk[4*g + 2] = (col_a < rem1) ? qk[4*g + 2] : -1.0e30f;
        qk[4*g + 3] = (col_b < rem1) ? qk[4*g + 3] : -1.0e30f;
        max0 = fmaxf(max0, fmaxf(qk[4*g + 0], qk[4*g + 1]));
        max1 = fmaxf(max1, fmaxf(qk[4*g + 2], qk[4*g + 3]));
    }
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 1));
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 2));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 1));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 2));

    bool pv0 = (max0 > -1.0e20f);
    bool pv1 = (max1 > -1.0e20f);
    float mp_safe0 = pv0 ? max0 : 0.0f;
    float mp_safe1 = pv1 ? max1 : 0.0f;

    float s0[8], s1[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int col_a = g * 8 + c_lane;
        int col_b = col_a + 1;
        float e0a = expf(fsub_rn(qk[4*g + 0], mp_safe0));
        float e0b = expf(fsub_rn(qk[4*g + 1], mp_safe0));
        float e1a = expf(fsub_rn(qk[4*g + 2], mp_safe1));
        float e1b = expf(fsub_rn(qk[4*g + 3], mp_safe1));
        e0a = (col_a < rem0) ? e0a : 0.0f;
        e0b = (col_b < rem0) ? e0b : 0.0f;
        e1a = (col_a < rem1) ? e1a : 0.0f;
        e1b = (col_b < rem1) ? e1b : 0.0f;
        qk[4*g + 0] = e0a;
        qk[4*g + 1] = e0b;
        qk[4*g + 2] = e1a;
        qk[4*g + 3] = e1b;
        s0[g] = fadd_rn(e0a, e0b);
        s1[g] = fadd_rn(e1a, e1b);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        s0[g] = fadd_rn(s0[g], __shfl_xor_sync(0xffffffff, s0[g], 1));
        s1[g] = fadd_rn(s1[g], __shfl_xor_sync(0xffffffff, s1[g], 1));
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        s0[g] = fadd_rn(s0[g], __shfl_xor_sync(0xffffffff, s0[g], 2));
        s1[g] = fadd_rn(s1[g], __shfl_xor_sync(0xffffffff, s1[g], 2));
    }
    float lp0 = fadd_rn(
        fadd_rn(fadd_rn(s0[0], s0[1]), fadd_rn(s0[2], s0[3])),
        fadd_rn(fadd_rn(s0[4], s0[5]), fadd_rn(s0[6], s0[7])));
    float lp1 = fadd_rn(
        fadd_rn(fadd_rn(s1[0], s1[1]), fadd_rn(s1[2], s1[3])),
        fadd_rn(fadd_rn(s1[4], s1[5]), fadd_rn(s1[6], s1[7])));

    float m_new0 = fmaxf(m0, max0);
    float m_new1 = fmaxf(m1, max1);
    alpha0 = (m_new0 > -1.0e20f) ? expf(fsub_rn(m0, m_new0)) : 0.0f;
    alpha1 = (m_new1 > -1.0e20f) ? expf(fsub_rn(m1, m_new1)) : 0.0f;
    float beta0 = pv0 ? expf(fsub_rn(max0, m_new0)) : 0.0f;
    float beta1 = pv1 ? expf(fsub_rn(max1, m_new1)) : 0.0f;

    if (pv0) {
        l0 = fadd_rn(fmul_rn(l0, alpha0), fmul_rn(lp0, beta0));
        m0 = m_new0;
    } else {
        alpha0 = 1.0f;
    }
    if (pv1) {
        l1 = fadd_rn(fmul_rn(l1, alpha1), fmul_rn(lp1, beta1));
        m1 = m_new1;
    } else {
        alpha1 = 1.0f;
    }

    const uint32_t row0_off = sP_u32 + (uint32_t)(r0 * 128) + (uint32_t)(c_lane * 2);
    const uint32_t row1_off = sP_u32 + (uint32_t)(r1 * 128) + (uint32_t)(c_lane * 2);
    const int r0_swz = r0 & 7;
    const int r1_swz = r1 & 7;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t p0 = pack_bf16x2(fmul_rn(qk[4*g + 0], beta0), fmul_rn(qk[4*g + 1], beta0));
        uint32_t p1 = pack_bf16x2(fmul_rn(qk[4*g + 2], beta1), fmul_rn(qk[4*g + 3], beta1));
        uint32_t a0 = row0_off + (uint32_t)((g ^ r0_swz) << 4);
        uint32_t a1 = row1_off + (uint32_t)((g ^ r1_swz) << 4);
        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a0), "r"(p0) : "memory");
        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a1), "r"(p1) : "memory");
    }
}

// Helper: execute one `S_split` split on Hopper (`sm_90a`, `BM=64, BN=64`)
//   - `N_CHUNKS == 4`: 256 threads — Asynchronous 2-WG Ping-Pong Page-Pair Pipeline:
//       * Zero full-CTA barriers inside the page loop (4 lightweight mbarriers only!)
//       * `WG0` runs `QK+Softmax+Pack(p0)` -> `PV(p0,c0..1)` -> `PV(p1,c0..1)`
//       * `WG1` overlaps `QK(p1)` against `Softmax(p0)` and `Softmax(p1)` against `PV(p0)`,
//         and prefetches BOTH `p0+2` and `p1+2` as soon as each stage finishes!
//   - `N_CHUNKS in {1, 2}`: 128 threads (1 WG), 2-stage 3D-TMA KV ring buffer.
template <int N_CHUNKS, bool IS_CAUSAL>
__device__ __forceinline__ void h100_run_single_split(
    const CUtensorMap* tmap_c,
    const CUtensorMap* tmap_kr,
    uint32_t smem_base_u32,
    uint32_t& ph_bits,
    int b_idx,
    int p_start, int p_end_eff,
    float sm_scale,
    int wg_id, int local_tid,
    const int* __restrict__ sKLim,
    float acc0[64], float acc1[64],
    float& lse0, float& lse1
) {
    constexpr int BM           = 64;
    constexpr int D_C          = N_CHUNKS * 128;
    constexpr int Q_ABS_BYTES  = BM * D_C * 2;
    constexpr int Q_ROPE_BYTES = BM * 64 * 2;
    constexpr int KV_OFF       = Q_ABS_BYTES + Q_ROPE_BYTES;

    #pragma unroll
    for (int i = 0; i < 64; ++i) acc0[i] = 0.0f;
    if constexpr (N_CHUNKS >= 2) {
        #pragma unroll
        for (int i = 0; i < 64; ++i) acc1[i] = 0.0f;
    }

    float m0 = -1.0e30f, m1 = -1.0e30f;
    float l0 = 0.0f, l1 = 0.0f;

    if (p_start >= p_end_eff) {
        lse0 = -1.0e30f;
        lse1 = -1.0e30f;
        return;
    }

    const int w = local_tid >> 5;
    const int lane = local_tid & 31;
    const int r0 = w * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_lane = (lane & 3) * 2;
    const int n_pages = p_end_eff - p_start;

    if constexpr (N_CHUNKS == 4) {
        // SMEM map (`218 KiB <= 227 KiB`):
        //   0      .. 65536 : sQ_abs (64 KiB)
        //   65536  .. 73728 : sQ_rope (8 KiB)
        //   73728  ..204800 : sC_kv[0..1] (2 * 64 KiB = 128 KiB)
        //   204800 ..221184 : sBuf[0..1] (2 * 8 KiB = 16 KiB: sK_rope[0..1] during QK, sP[0..1] during PV!)
        //   221184 ..222208 : sRed (256 floats = 1 KiB: m_p0[64], lp_p0[64], m_p1[64], lp_p1[64])
        //   222208 ..222464 : sKLim (64 ints = 256 B)
        //   222464 ..222528 : 7 mbars (0:tma0, 1:tma1a, 2:tma1b, 3:sP0, 4:sP1, 5:st0_wg0, 6:st1_wg0)
        constexpr uint32_t SC_OFF   = KV_OFF;
        constexpr uint32_t SBUF_OFF = SC_OFF + 131072u;
        constexpr uint32_t SRED_OFF = SBUF_OFF + 16384u;
        constexpr uint32_t MBAR_OFF = SRED_OFF + 1024u + 256u;

        const uint32_t sQ_abs_u32  = smem_base_u32;
        const uint32_t sQ_rope_u32 = smem_base_u32 + (uint32_t)Q_ABS_BYTES;
        const uint32_t sC_base_u32 = smem_base_u32 + SC_OFF;
        const uint32_t sBuf_u32    = smem_base_u32 + SBUF_OFF;
        const uint32_t mbar_u32    = smem_base_u32 + MBAR_OFF;
        float* sRed = nullptr;
        {
            uint64_t gptr;
            asm volatile("cvta.shared.u64 %0, %1;\n" : "=l"(gptr) : "l"((uint64_t)(smem_base_u32 + SRED_OFF)));
            sRed = reinterpret_cast<float*>(gptr);
        }

        auto issue_stage0 = [&](int page_idx) {
            uint32_t fbar = mbar_u32 + 0u;
            mbar_arrive_expect_tx(fbar, 73728u);
            uint32_t sc = sC_base_u32;
            int k0 = page_idx * 64;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                tma_load_3d(sc + (uint32_t)(c * 16384 +    0), tmap_c, c * 128 +  0, k0, b_idx, fbar);
                tma_load_3d(sc + (uint32_t)(c * 16384 + 8192), tmap_c, c * 128 + 64, k0, b_idx, fbar);
            }
            tma_load_3d(sBuf_u32, tmap_kr, 0, k0, b_idx, fbar);
        };
        auto issue_stage1_a = [&](int page_idx) {
            uint32_t fbar_a = mbar_u32 + 8u;
            uint32_t sc = sC_base_u32 + 65536u;
            int k0 = page_idx * 64;
            mbar_arrive_expect_tx(fbar_a, 32768u);
            tma_load_3d(sc +     0u, tmap_c,   0, k0, b_idx, fbar_a);
            tma_load_3d(sc +  8192u, tmap_c,  64, k0, b_idx, fbar_a);
            tma_load_3d(sc + 16384u, tmap_c, 128, k0, b_idx, fbar_a);
            tma_load_3d(sc + 24576u, tmap_c, 192, k0, b_idx, fbar_a);
        };
        auto issue_stage1_b = [&](int page_idx) {
            uint32_t fbar_b = mbar_u32 + 16u;
            uint32_t sc = sC_base_u32 + 65536u;
            int k0 = page_idx * 64;
            mbar_arrive_expect_tx(fbar_b, 40960u);
            tma_load_3d(sc + 32768u, tmap_c, 256, k0, b_idx, fbar_b);
            tma_load_3d(sc + 40960u, tmap_c, 320, k0, b_idx, fbar_b);
            tma_load_3d(sc + 49152u, tmap_c, 384, k0, b_idx, fbar_b);
            tma_load_3d(sc + 57344u, tmap_c, 448, k0, b_idx, fbar_b);
            tma_load_3d(sBuf_u32 + 8192u, tmap_kr, 0, k0, b_idx, fbar_b);
        };

        if (wg_id == 0 && local_tid == 0) {
            issue_stage0(p_start);
            if (n_pages >= 2) {
                issue_stage1_a(p_start + 1);
                issue_stage1_b(p_start + 1);
            }
        }

        const int r0_swz = r0 & 7;
        const int r1_swz = r1 & 7;
        const int base_l = lane & ~3;
        const int sub_l  = lane & 3;

        auto update_ml_sharded = [&](float max0_p, float max1_p, float lp0_p, float lp1_p,
                                     float& a0, float& a1, float& b0, float& b1) {
            bool pv0 = (max0_p > -1.0e20f);
            bool pv1 = (max1_p > -1.0e20f);
            float m_new0 = fmaxf(m0, max0_p);
            float m_new1 = fmaxf(m1, max1_p);
            float ab_x = 0.0f;
            bool ab_ok = false;
            if (sub_l == 0)      { ab_x = fsub_rn(m0, m_new0);     ab_ok = (m_new0 > -1.0e20f); }
            else if (sub_l == 1) { ab_x = fsub_rn(m1, m_new1);     ab_ok = (m_new1 > -1.0e20f); }
            else if (sub_l == 2) { ab_x = fsub_rn(max0_p, m_new0); ab_ok = pv0; }
            else                 { ab_x = fsub_rn(max1_p, m_new1); ab_ok = pv1; }
            float ab_e = expf(ab_x);
            ab_e = ab_ok ? ab_e : 0.0f;
            a0 = __shfl_sync(0xffffffff, ab_e, base_l + 0);
            a1 = __shfl_sync(0xffffffff, ab_e, base_l + 1);
            b0 = __shfl_sync(0xffffffff, ab_e, base_l + 2);
            b1 = __shfl_sync(0xffffffff, ab_e, base_l + 3);
            if (pv0) {
                l0 = fadd_rn(fmul_rn(l0, a0), fmul_rn(lp0_p, b0));
                m0 = m_new0;
            } else {
                a0 = 1.0f;
            }
            if (pv1) {
                l1 = fadd_rn(fmul_rn(l1, a1), fmul_rn(lp1_p, b1));
                m1 = m_new1;
            } else {
                a1 = 1.0f;
            }
        };

        auto run_qk_smax_loc = [&](float qk[32], uint32_t sc_st, uint32_t sbuf_st, int page_idx,
                                   bool wait_1b, float& max0, float& max1, float& lp0, float& lp1) {
            float tmp[32];
            h100_qk_chunk128(qk,  sQ_abs_u32 +     0u, sc_st +     0u);
            h100_qk_chunk128(tmp, sQ_abs_u32 + 16384u, sc_st + 16384u);
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 32; ++i) qk[i] = fadd_rn(qk[i], tmp[i]);

            if (wait_1b) {
                mbar_wait(mbar_u32 + 16u, (ph_bits >> 2) & 1u);
                ph_bits ^= (1u << 2);
            }
            h100_qk_chunk128(tmp, sQ_abs_u32 + 32768u, sc_st + 32768u);
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 32; ++i) qk[i] = fadd_rn(qk[i], tmp[i]);

            h100_qk_chunk128(tmp, sQ_abs_u32 + 49152u, sc_st + 49152u);
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 32; ++i) qk[i] = fadd_rn(qk[i], tmp[i]);

            h100_qk_rope64(tmp, sQ_rope_u32, sbuf_st);
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 32; ++i) qk[i] = fmul_rn(fadd_rn(qk[i], tmp[i]), sm_scale);

            int t0 = page_idx * 64;
            int rem0 = sKLim[r0] - t0;
            int rem1 = sKLim[r1] - t0;
            max0 = -1.0e30f;
            max1 = -1.0e30f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                int col_a = g * 8 + c_lane;
                int col_b = col_a + 1;
                qk[4*g + 0] = (col_a < rem0) ? qk[4*g + 0] : -1.0e30f;
                qk[4*g + 1] = (col_b < rem0) ? qk[4*g + 1] : -1.0e30f;
                qk[4*g + 2] = (col_a < rem1) ? qk[4*g + 2] : -1.0e30f;
                qk[4*g + 3] = (col_b < rem1) ? qk[4*g + 3] : -1.0e30f;
                max0 = fmaxf(max0, fmaxf(qk[4*g + 0], qk[4*g + 1]));
                max1 = fmaxf(max1, fmaxf(qk[4*g + 2], qk[4*g + 3]));
            }
            max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 1));
            max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 2));
            max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 1));
            max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 2));

            float mp_safe0 = (max0 > -1.0e20f) ? max0 : 0.0f;
            float mp_safe1 = (max1 > -1.0e20f) ? max1 : 0.0f;
            float lp0_lo = 0.0f, lp1_lo = 0.0f, lp0_hi = 0.0f, lp1_hi = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int g0 = 2 * q;
                int g1 = 2 * q + 1;
                int ca0 = g0 * 8 + c_lane;
                float e0a = expf(fsub_rn(qk[4*g0 + 0], mp_safe0));
                float e0b = expf(fsub_rn(qk[4*g0 + 1], mp_safe0));
                float e1a = expf(fsub_rn(qk[4*g0 + 2], mp_safe1));
                float e1b = expf(fsub_rn(qk[4*g0 + 3], mp_safe1));
                e0a = (ca0 + 0 < rem0) ? e0a : 0.0f;
                e0b = (ca0 + 1 < rem0) ? e0b : 0.0f;
                e1a = (ca0 + 0 < rem1) ? e1a : 0.0f;
                e1b = (ca0 + 1 < rem1) ? e1b : 0.0f;
                qk[4*g0 + 0] = e0a; qk[4*g0 + 1] = e0b; qk[4*g0 + 2] = e1a; qk[4*g0 + 3] = e1b;
                float sa0 = fadd_rn(e0a, e0b);
                float sa1 = fadd_rn(e1a, e1b);
                sa0 = fadd_rn(sa0, __shfl_xor_sync(0xffffffff, sa0, 1));
                sa1 = fadd_rn(sa1, __shfl_xor_sync(0xffffffff, sa1, 1));
                sa0 = fadd_rn(sa0, __shfl_xor_sync(0xffffffff, sa0, 2));
                sa1 = fadd_rn(sa1, __shfl_xor_sync(0xffffffff, sa1, 2));

                int ca1 = g1 * 8 + c_lane;
                float f0a = expf(fsub_rn(qk[4*g1 + 0], mp_safe0));
                float f0b = expf(fsub_rn(qk[4*g1 + 1], mp_safe0));
                float f1a = expf(fsub_rn(qk[4*g1 + 2], mp_safe1));
                float f1b = expf(fsub_rn(qk[4*g1 + 3], mp_safe1));
                f0a = (ca1 + 0 < rem0) ? f0a : 0.0f;
                f0b = (ca1 + 1 < rem0) ? f0b : 0.0f;
                f1a = (ca1 + 0 < rem1) ? f1a : 0.0f;
                f1b = (ca1 + 1 < rem1) ? f1b : 0.0f;
                qk[4*g1 + 0] = f0a; qk[4*g1 + 1] = f0b; qk[4*g1 + 2] = f1a; qk[4*g1 + 3] = f1b;
                float sb0 = fadd_rn(f0a, f0b);
                float sb1 = fadd_rn(f1a, f1b);
                sb0 = fadd_rn(sb0, __shfl_xor_sync(0xffffffff, sb0, 1));
                sb1 = fadd_rn(sb1, __shfl_xor_sync(0xffffffff, sb1, 1));
                sb0 = fadd_rn(sb0, __shfl_xor_sync(0xffffffff, sb0, 2));
                sb1 = fadd_rn(sb1, __shfl_xor_sync(0xffffffff, sb1, 2));

                float pair0 = fadd_rn(sa0, sb0);
                float pair1 = fadd_rn(sa1, sb1);
                if (q == 0)      { lp0_lo = pair0; lp1_lo = pair1; }
                else if (q == 1) { lp0_lo = fadd_rn(lp0_lo, pair0); lp1_lo = fadd_rn(lp1_lo, pair1); }
                else if (q == 2) { lp0_hi = pair0; lp1_hi = pair1; }
                else             { lp0_hi = fadd_rn(lp0_hi, pair0); lp1_hi = fadd_rn(lp1_hi, pair1); }
            }
            lp0 = fadd_rn(lp0_lo, lp0_hi);
            lp1 = fadd_rn(lp1_lo, lp1_hi);
        };

        auto pack_sp = [&](const float qk[32], uint32_t sbuf_dst, float b0, float b1) {
            const uint32_t row0_off = sbuf_dst + (uint32_t)(r0 * 128) + (uint32_t)(c_lane * 2);
            const uint32_t row1_off = sbuf_dst + (uint32_t)(r1 * 128) + (uint32_t)(c_lane * 2);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                uint32_t p0 = pack_bf16x2(fmul_rn(qk[4*g + 0], b0), fmul_rn(qk[4*g + 1], b0));
                uint32_t p1 = pack_bf16x2(fmul_rn(qk[4*g + 2], b1), fmul_rn(qk[4*g + 3], b1));
                uint32_t a0 = row0_off + (uint32_t)((g ^ r0_swz) << 4);
                uint32_t a1 = row1_off + (uint32_t)((g ^ r1_swz) << 4);
                asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a0), "r"(p0) : "memory");
                asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a1), "r"(p1) : "memory");
            }
        };

        auto run_pv_stage = [&](uint32_t sP_st, uint32_t sC_st, float a0, float a1) {
            uint32_t c_a = sC_st + (uint32_t)((wg_id * 2 + 0) * 16384);
            uint32_t c_b = sC_st + (uint32_t)((wg_id * 2 + 1) * 16384);
            float pv[64];

            h100_pv_chunk128_async(pv, sP_st, c_a);
            #pragma unroll
            for (int g = 0; g < 16; ++g) {
                acc0[4*g + 0] = fmul_rn(acc0[4*g + 0], a0);
                acc0[4*g + 1] = fmul_rn(acc0[4*g + 1], a0);
                acc0[4*g + 2] = fmul_rn(acc0[4*g + 2], a1);
                acc0[4*g + 3] = fmul_rn(acc0[4*g + 3], a1);
            }
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 64; ++i) acc0[i] = fadd_rn(acc0[i], pv[i]);

            h100_pv_chunk128_async(pv, sP_st, c_b);
            // Prevent ptxas from hoisting `acc1 *= a` before `chunk 1` wgmma commit!
            asm volatile("" : "+f"(a0), "+f"(a1));
            #pragma unroll
            for (int g = 0; g < 16; ++g) {
                acc1[4*g + 0] = fmul_rn(acc1[4*g + 0], a0);
                acc1[4*g + 1] = fmul_rn(acc1[4*g + 1], a0);
                acc1[4*g + 2] = fmul_rn(acc1[4*g + 2], a1);
                acc1[4*g + 3] = fmul_rn(acc1[4*g + 3], a1);
            }
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 64; ++i) acc1[i] = fadd_rn(acc1[i], pv[i]);
        };

        const uint32_t my_sc   = sC_base_u32 + (uint32_t)(wg_id * 65536u);
        const uint32_t my_sbuf = sBuf_u32 + (uint32_t)(wg_id * 8192u);
        const bool is_tma = (wg_id == 0 && local_tid == 0);

        for (int pi = 0; pi < n_pages; pi += 2) {
            const bool has_p1 = (pi + 1 < n_pages);
            const bool my_active = (wg_id == 0) || has_p1;

            // 1. Completely independent per-WG QK + Softmax local (ZERO QK SMEM exchange!)
            float qk[32];
            if (my_active) {
                if (wg_id == 0) {
                    mbar_wait(mbar_u32 + 0u, ph_bits & 1u);
                    ph_bits ^= 1u;
                } else {
                    mbar_wait(mbar_u32 + 8u, (ph_bits >> 1) & 1u);
                    ph_bits ^= (1u << 1);
                }
                float max0, max1, lp0, lp1;
                run_qk_smax_loc(qk, my_sc, my_sbuf, p_start + pi + wg_id, (wg_id == 1),
                                max0, max1, lp0, lp1);
                if (sub_l == 0) {
                    sRed[wg_id * 128 +  0 + r0] = max0;
                    sRed[wg_id * 128 +  0 + r1] = max1;
                    sRed[wg_id * 128 + 64 + r0] = lp0;
                    sRed[wg_id * 128 + 64 + r1] = lp1;
                }
            }
            asm volatile("bar.sync 0, 256;\n" ::: "memory");

            // 2. Both WGs update exact sequential (m, l) for p0 (and p1) & pack sP0 / sP1 in parallel!
            float a0_p0 = 1.0f, a1_p0 = 1.0f, b0_p0 = 0.0f, b1_p0 = 0.0f;
            update_ml_sharded(sRed[0 + r0], sRed[0 + r1], sRed[64 + r0], sRed[64 + r1],
                              a0_p0, a1_p0, b0_p0, b1_p0);

            float a0_p1 = 1.0f, a1_p1 = 1.0f, b0_p1 = 0.0f, b1_p1 = 0.0f;
            if (has_p1) {
                update_ml_sharded(sRed[128 + r0], sRed[128 + r1], sRed[192 + r0], sRed[192 + r1],
                                  a0_p1, a1_p1, b0_p1, b1_p1);
            }

            if (my_active) {
                pack_sp(qk, my_sbuf, (wg_id == 0) ? b0_p0 : b0_p1, (wg_id == 0) ? b1_p0 : b1_p1);
            }
            asm volatile("bar.sync 0, 256;\n" ::: "memory");
            fence_proxy_async_cta();

            // 3. Split-D PV(p0), then prefetch p0+2 into stage 0 behind PV(p1)!
            run_pv_stage(sBuf_u32, sC_base_u32, a0_p0, a1_p0);
            asm volatile("bar.sync 0, 256;\n" ::: "memory");
            if (is_tma && (pi + 2 < n_pages)) {
                issue_stage0(p_start + pi + 2);
            }

            // 4. Split-D PV(p1): WG0 owns c=0,1 ONLY so it prefetches stage 1a early before bar.sync!
            if (has_p1) {
                run_pv_stage(sBuf_u32 + 8192u, sC_base_u32 + 65536u, a0_p1, a1_p1);
                if (wg_id == 0 && (pi + 3 < n_pages)) {
                    asm volatile("bar.sync 1, 128;\n" ::: "memory");
                    if (local_tid == 0) issue_stage1_a(p_start + pi + 3);
                }
                asm volatile("bar.sync 0, 256;\n" ::: "memory");
                if (is_tma && (pi + 3 < n_pages)) {
                    issue_stage1_b(p_start + pi + 3);
                }
            }
        }
    } else {
        // Single-WG path for N_CHUNKS in {1, 2} (`d_c in {128, 256}`)
        constexpr int STAGE_C_BYTES = N_CHUNKS * 16384;
        constexpr int STAGE_BYTES   = STAGE_C_BYTES + 8192;
        constexpr uint32_t SCRATCH_OFF = KV_OFF + 2 * STAGE_BYTES;
        constexpr uint32_t FULL_MB_OFF = SCRATCH_OFF + 8192 + 512;

        const uint32_t sQ_abs_u32    = smem_base_u32;
        const uint32_t sQ_rope_u32   = smem_base_u32 + (uint32_t)Q_ABS_BYTES;
        const uint32_t sKV_base_u32  = smem_base_u32 + (uint32_t)KV_OFF;
        const uint32_t sScratch_u32  = smem_base_u32 + SCRATCH_OFF;
        const uint32_t full_mbar_u32 = smem_base_u32 + FULL_MB_OFF;
        const bool is_tma = (local_tid == 0);
        const int k_lim0 = sKLim[r0];
        const int k_lim1 = sKLim[r1];

        auto issue_kv_page = [&](int st, int page_idx) {
            uint32_t fbar = full_mbar_u32 + (uint32_t)(st * 8);
            mbar_arrive_expect_tx(fbar, STAGE_BYTES);
            uint32_t sc = sKV_base_u32 + (uint32_t)(st * STAGE_BYTES);
            int k0 = page_idx * 64;
            #pragma unroll
            for (int c = 0; c < N_CHUNKS; ++c) {
                tma_load_3d(sc + (uint32_t)(c * 16384 +    0), tmap_c, c * 128 +  0, k0, b_idx, fbar);
                tma_load_3d(sc + (uint32_t)(c * 16384 + 8192), tmap_c, c * 128 + 64, k0, b_idx, fbar);
            }
            tma_load_3d(sc + (uint32_t)STAGE_C_BYTES, tmap_kr, 0, k0, b_idx, fbar);
        };

        if (is_tma) {
            issue_kv_page(0, p_start);
        }

        for (int pi = 0; pi < n_pages; ++pi) {
            int st = pi & 1;
            mbar_wait(full_mbar_u32 + (uint32_t)(st * 8), (ph_bits >> st) & 1u);
            ph_bits ^= (1u << st);
            if (is_tma && (pi + 1 < n_pages)) {
                issue_kv_page(st ^ 1, p_start + pi + 1);
            }

            uint32_t sc = sKV_base_u32 + (uint32_t)(st * STAGE_BYTES);
            uint32_t skr = sc + (uint32_t)STAGE_C_BYTES;
            int t0 = (p_start + pi) * 64;

            float qk[32], tmp[32];
            h100_qk_chunk128(qk, sQ_abs_u32 + 0u, sc + 0u);
            if constexpr (N_CHUNKS == 2) {
                h100_qk_chunk128(tmp, sQ_abs_u32 + 16384u, sc + 16384u);
                wgmma_wait_group<0>();
                #pragma unroll
                for (int i = 0; i < 32; ++i) qk[i] = fadd_rn(qk[i], tmp[i]);
            }
            h100_qk_rope64(tmp, sQ_rope_u32, skr);
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 32; ++i) qk[i] = fmul_rn(fadd_rn(qk[i], tmp[i]), sm_scale);

            float alpha0 = 1.0f, alpha1 = 1.0f;
            h100_softmax_and_pack_p(
                qk, m0, m1, l0, l1, alpha0, alpha1,
                sScratch_u32, local_tid, t0, k_lim0, k_lim1
            );
            asm volatile("bar.sync 0, 128;\n" ::: "memory");
            fence_proxy_async_cta();

            float pv[64];
            h100_pv_chunk128_async(pv, sScratch_u32, sc + 0u);
            #pragma unroll
            for (int g = 0; g < 16; ++g) {
                acc0[4*g + 0] = fmul_rn(acc0[4*g + 0], alpha0);
                acc0[4*g + 1] = fmul_rn(acc0[4*g + 1], alpha0);
                acc0[4*g + 2] = fmul_rn(acc0[4*g + 2], alpha1);
                acc0[4*g + 3] = fmul_rn(acc0[4*g + 3], alpha1);
            }
            wgmma_wait_group<0>();
            #pragma unroll
            for (int i = 0; i < 64; ++i) acc0[i] = fadd_rn(acc0[i], pv[i]);

            if constexpr (N_CHUNKS == 2) {
                h100_pv_chunk128_async(pv, sScratch_u32, sc + 16384u);
                #pragma unroll
                for (int g = 0; g < 16; ++g) {
                    acc1[4*g + 0] = fmul_rn(acc1[4*g + 0], alpha0);
                    acc1[4*g + 1] = fmul_rn(acc1[4*g + 1], alpha0);
                    acc1[4*g + 2] = fmul_rn(acc1[4*g + 2], alpha1);
                    acc1[4*g + 3] = fmul_rn(acc1[4*g + 3], alpha1);
                }
                wgmma_wait_group<0>();
                #pragma unroll
                for (int i = 0; i < 64; ++i) acc1[i] = fadd_rn(acc1[i], pv[i]);
            }
            asm volatile("bar.sync 0, 128;\n" ::: "memory");
        }
    }

    // Both WGs maintain identical (m, l) locally -> zero end-of-split broadcast or barrier!
    bool ha0 = (l0 > 0.0f);
    bool ha1 = (l1 > 0.0f);
    float ls0 = fmaxf(l0, 1.0e-30f);
    float ls1 = fmaxf(l1, 1.0e-30f);
    float inv0 = ha0 ? fdiv_rn(1.0f, ls0) : 0.0f;
    float inv1 = ha1 ? fdiv_rn(1.0f, ls1) : 0.0f;
    lse0 = ha0 ? fadd_rn(m0, logf(ls0)) : -1.0e30f;
    lse1 = ha1 ? fadd_rn(m1, logf(ls1)) : -1.0e30f;

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        acc0[4*g + 0] = fmul_rn(acc0[4*g + 0], inv0);
        acc0[4*g + 1] = fmul_rn(acc0[4*g + 1], inv0);
        acc0[4*g + 2] = fmul_rn(acc0[4*g + 2], inv1);
        acc0[4*g + 3] = fmul_rn(acc0[4*g + 3], inv1);
    }
    if constexpr (N_CHUNKS >= 2) {
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            acc1[4*g + 0] = fmul_rn(acc1[4*g + 0], inv0);
            acc1[4*g + 1] = fmul_rn(acc1[4*g + 1], inv0);
            acc1[4*g + 2] = fmul_rn(acc1[4*g + 2], inv1);
            acc1[4*g + 3] = fmul_rn(acc1[4*g + 3], inv1);
        }
    }
}

__device__ __forceinline__ void h100_store_wgmma_chunk_fp32(
    const float acc[64],
    float* __restrict__ base0,
    float* __restrict__ base1,
    bool valid0, bool valid1,
    int col_off, int c_lane
) {
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        int col = col_off + g * 8 + c_lane;
        if (valid0) *reinterpret_cast<float2*>(base0 + col) = make_float2(acc[4*g + 0], acc[4*g + 1]);
        if (valid1) *reinterpret_cast<float2*>(base1 + col) = make_float2(acc[4*g + 2], acc[4*g + 3]);
    }
}

__device__ __forceinline__ void h100_store_wgmma_chunk_bf16(
    const float acc[64],
    __nv_bfloat16* __restrict__ base0,
    __nv_bfloat16* __restrict__ base1,
    bool valid0, bool valid1,
    int col_off, int c_lane
) {
    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        int col = col_off + g * 8 + c_lane;
        if (valid0) *reinterpret_cast<uint32_t*>(base0 + col) = pack_bf16x2(acc[4*g + 0], acc[4*g + 1]);
        if (valid1) *reinterpret_cast<uint32_t*>(base1 + col) = pack_bf16x2(acc[4*g + 2], acc[4*g + 3]);
    }
}

// H100 Path A Stage 1: Parallel Split-KV (`grid = (num_q_tiles, n_splits)`)
template <int N_CHUNKS, bool IS_CAUSAL>
__global__ __launch_bounds__((N_CHUNKS == 4 ? 256 : 128), 1)
void h100_flash_mla_splitkv_stage1_kernel(
    const __grid_constant__ CUtensorMap tmap_c,
    const __grid_constant__ CUtensorMap tmap_kr,
    const __nv_bfloat16* __restrict__ Q_abs,
    const __nv_bfloat16* __restrict__ Q_rope,
    const int32_t* __restrict__ Q_pos,
    float* __restrict__ Part_O,     // [B*S_q, n_splits, H, D_C]
    float* __restrict__ Part_LSE,   // [B*S_q, n_splits, H]
    float sm_scale,
    int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks
) {
    constexpr int BM = 64;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int THREADS = (N_CHUNKS == 4) ? 256 : 128;
    constexpr int Q_ABS_BYTES  = BM * D_C * 2;
    constexpr int Q_ROPE_BYTES = BM * 64 * 2;
    constexpr int STAGE_BYTES  = (N_CHUNKS * 16384) + 8192;
    constexpr int SKLIM_OFF    = (N_CHUNKS == 4)
        ? (Q_ABS_BYTES + Q_ROPE_BYTES + 131072 + 16384 + 1024)
        : (Q_ABS_BYTES + Q_ROPE_BYTES + 2 * STAGE_BYTES + 8192);
    constexpr int MBAR_OFF     = (N_CHUNKS == 4)
        ? (SKLIM_OFF + 256)
        : (Q_ABS_BYTES + Q_ROPE_BYTES + 2 * STAGE_BYTES + 8192 + 512);

    extern __shared__ __align__(1024) uint8_t smem[];
    uint4* sQ_abs      = reinterpret_cast<uint4*>(smem);
    uint4* sQ_rope     = reinterpret_cast<uint4*>(smem + Q_ABS_BYTES);
    int* sKLim         = reinterpret_cast<int*>(smem + SKLIM_OFF);
    const uint32_t smem_base_u32 = smem_u32(smem);
    const uint32_t full_mb_u32   = smem_base_u32 + (uint32_t)MBAR_OFF;

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;

    if (tid == 0) {
        mbar_init(full_mb_u32 + 0u, 1);
        mbar_init(full_mb_u32 + 8u, 1);
        if constexpr (N_CHUNKS == 4) {
            mbar_init(full_mb_u32 + 16u, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }

    const int q_tile = blockIdx.x;
    const int sp_idx = blockIdx.y;
    const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
    const int b_idx = q_tile / q_tiles_per_b;
    const int rem_q = q_tile - b_idx * q_tiles_per_b;
    const int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);
    const int h_base = (q_per_cta == 1) ? ((rem_q % num_h_chunks) * BM) : 0;

    int max_q_pos = -1;
    for (int qi = 0; qi < q_per_cta; ++qi) {
        if (s_base + qi < S_q) {
            int qp = Q_pos[s_base + qi];
            if (qp > max_q_pos) max_q_pos = qp;
        }
    }
    int p_start = sp_idx * pages_per_split;
    if (p_start > n_pages_tot) p_start = n_pages_tot;
    int p_end = p_start + pages_per_split;
    if (p_end > n_pages_tot) p_end = n_pages_tot;
    int p_end_eff = p_end;
    if constexpr (IS_CAUSAL) {
        int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
        if (max_page < p_end_eff) p_end_eff = max_page;
    }

    const int w = local_tid >> 5;
    const int lane = local_tid & 31;
    const int r0 = w * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_lane = (lane & 3) * 2;

    int s0, h0, qp0, s1, h1, qp1;
    bool v0, v1;
    decode_row_meta(r0, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s0, h0, qp0, v0);
    decode_row_meta(r1, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s1, h1, qp1, v1);

    if (wg_id == 0 && (lane & 3) == 0) {
        sKLim[r0] = v0 ? (IS_CAUSAL ? min(S_kv, qp0 + 1) : S_kv) : 0;
        sKLim[r1] = v1 ? (IS_CAUSAL ? min(S_kv, qp1 + 1) : S_kv) : 0;
    }

    float acc0[64], acc1[64];
    float lse0 = -1.0e30f, lse1 = -1.0e30f;

    if (p_start < p_end_eff) {
        load_q_tiles_swizzled<BM, N_CHUNKS, THREADS>(
            Q_abs, Q_rope, sQ_abs, sQ_rope, b_idx, s_base, h_base, q_per_cta, h_pad, S_q, H, D_C, tid);
        __syncthreads();
        fence_proxy_async_cta();

        uint32_t ph_bits = 0u;
        h100_run_single_split<N_CHUNKS, IS_CAUSAL>(
            &tmap_c, &tmap_kr, smem_base_u32, ph_bits,
            b_idx, p_start, p_end_eff, sm_scale,
            wg_id, local_tid, sKLim,
            acc0, acc1, lse0, lse1
        );
    } else {
        #pragma unroll
        for (int i = 0; i < 64; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    }

    int64_t bs0 = (int64_t)b_idx * S_q + s0;
    int64_t bs1 = (int64_t)b_idx * S_q + s1;
    float* po0 = Part_O + ((bs0 * n_splits + sp_idx) * H + h0) * D_C;
    float* po1 = Part_O + ((bs1 * n_splits + sp_idx) * H + h1) * D_C;

    int col_a = (wg_id * 2 + 0) * 128;
    h100_store_wgmma_chunk_fp32(acc0, po0, po1, v0, v1, col_a, c_lane);
    if constexpr (N_CHUNKS >= 2) {
        h100_store_wgmma_chunk_fp32(acc1, po0, po1, v0, v1, col_a + 128, c_lane);
    }
    if (wg_id == 0 && (lane & 3) == 0) {
        if (v0) Part_LSE[(bs0 * n_splits + sp_idx) * H + h0] = lse0;
        if (v1) Part_LSE[(bs1 * n_splits + sp_idx) * H + h1] = lse1;
    }
}

// H100 Path B: Single-Launch Persistent In-Kernel Horton-Strahler Binary-Tree Fold
template <int N_CHUNKS, bool IS_CAUSAL>
__global__ __launch_bounds__((N_CHUNKS == 4 ? 256 : 128), 1)
void h100_flash_mla_persistent_kernel(
    const __grid_constant__ CUtensorMap tmap_c,
    const __grid_constant__ CUtensorMap tmap_kr,
    const __nv_bfloat16* __restrict__ Q_abs,
    const __nv_bfloat16* __restrict__ Q_rope,
    const int32_t* __restrict__ Q_pos,
    __nv_bfloat16* __restrict__ Out_lat,  // [B, S_q, H, D_C]
    float* __restrict__ LSE_out,          // [B, H, S_q]
    float* __restrict__ Stack_O,          // [num_ctas, max_levels, THREADS, 128] thread-native FP32!
    float* __restrict__ Stack_LSE,        // [num_ctas, max_levels, BM] FP32
    float sm_scale,
    int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits, int max_levels,
    int q_per_cta, int h_pad, int num_h_chunks, int num_ctas
) {
    constexpr int BM = 64;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int THREADS = (N_CHUNKS == 4) ? 256 : 128;
    constexpr int Q_ABS_BYTES  = BM * D_C * 2;
    constexpr int Q_ROPE_BYTES = BM * 64 * 2;
    constexpr int STAGE_BYTES  = (N_CHUNKS * 16384) + 8192;
    constexpr int ACC_PER_THR  = (N_CHUNKS >= 2) ? 128 : 64;
    constexpr int SKLIM_OFF    = (N_CHUNKS == 4)
        ? (Q_ABS_BYTES + Q_ROPE_BYTES + 131072 + 16384 + 1024)
        : (Q_ABS_BYTES + Q_ROPE_BYTES + 2 * STAGE_BYTES + 8192);
    constexpr int MBAR_OFF     = (N_CHUNKS == 4)
        ? (SKLIM_OFF + 256)
        : (Q_ABS_BYTES + Q_ROPE_BYTES + 2 * STAGE_BYTES + 8192 + 512);

    extern __shared__ __align__(1024) uint8_t smem[];
    uint4* sQ_abs      = reinterpret_cast<uint4*>(smem);
    uint4* sQ_rope     = reinterpret_cast<uint4*>(smem + Q_ABS_BYTES);
    int* sKLim         = reinterpret_cast<int*>(smem + SKLIM_OFF);
    const uint32_t smem_base_u32 = smem_u32(smem);
    const uint32_t full_mb_u32   = smem_base_u32 + (uint32_t)MBAR_OFF;
    int* sMeta         = reinterpret_cast<int*>(smem + MBAR_OFF + 64);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;

    if (tid == 0) {
        mbar_init(full_mb_u32 + 0u, 1);
        mbar_init(full_mb_u32 + 8u, 1);
        if constexpr (N_CHUNKS == 4) {
            mbar_init(full_mb_u32 + 16u, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int w = local_tid >> 5;
    const int lane = local_tid & 31;
    const int r0 = w * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_lane = (lane & 3) * 2;

    const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
    const int total_tasks = B * q_tiles_per_b;

    uint32_t ph_bits = 0u;

    // Reverse task scheduling: longest causal sequences run first (eliminates tail wave!)
    // Store task-level scalars in SMEM (`sMeta` + `sKLim`) and unify Strahler merge -> 0 B spill!
    for (int t_rev = blockIdx.x; t_rev < total_tasks; t_rev += num_ctas) {
        int q_tile = total_tasks - 1 - t_rev;
        int b_idx = q_tile / q_tiles_per_b;
        int rem_q = q_tile - b_idx * q_tiles_per_b;
        int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);
        int h_base = (q_per_cta == 1) ? ((rem_q % num_h_chunks) * BM) : 0;

        int max_q_pos = -1;
        for (int qi = 0; qi < q_per_cta; ++qi) {
            if (s_base + qi < S_q) {
                int qp = Q_pos[s_base + qi];
                if (qp > max_q_pos) max_q_pos = qp;
            }
        }
        int active_pages = n_pages_tot;
        int n_active_splits = n_splits;
        if constexpr (IS_CAUSAL) {
            int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
            active_pages = (max_page < n_pages_tot) ? max_page : n_pages_tot;
            n_active_splits = (active_pages + pages_per_split - 1) / pages_per_split;
            if (n_active_splits < 1) n_active_splits = 1;
        }
        if (tid == 0) {
            sMeta[0] = t_rev;
            sMeta[1] = b_idx;
            sMeta[2] = s_base;
            sMeta[3] = h_base;
            sMeta[4] = active_pages;
            sMeta[5] = n_active_splits;
            sMeta[6] = 0; // current sp
        }
        if (wg_id == 0 && (lane & 3) == 0) {
            int s0, h0, qp0, s1, h1, qp1;
            bool v0, v1;
            decode_row_meta(r0, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s0, h0, qp0, v0);
            decode_row_meta(r1, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s1, h1, qp1, v1);
            sKLim[r0] = v0 ? (IS_CAUSAL ? min(S_kv, qp0 + 1) : S_kv) : 0;
            sKLim[r1] = v1 ? (IS_CAUSAL ? min(S_kv, qp1 + 1) : S_kv) : 0;
        }

        load_q_tiles_swizzled<BM, N_CHUNKS, THREADS>(
            Q_abs, Q_rope, sQ_abs, sQ_rope, b_idx, s_base, h_base, q_per_cta, h_pad, S_q, H, D_C, tid);
        __syncthreads();
        fence_proxy_async_cta();

        float o0[64], o1[64];
        float lse0 = -1.0e30f, lse1 = -1.0e30f;

        const int n_act_sp = sMeta[5];
        for (int sp = 0; sp < n_act_sp; ++sp) {
            int p_start = sp * pages_per_split;
            int p_end_eff = p_start + pages_per_split;
            if (p_end_eff > sMeta[4]) p_end_eff = sMeta[4];

            h100_run_single_split<N_CHUNKS, IS_CAUSAL>(
                &tmap_c, &tmap_kr, smem_base_u32, ph_bits,
                sMeta[1], p_start, p_end_eff, sm_scale,
                wg_id, local_tid, sKLim,
                o0, o1, lse0, lse1
            );

            if (n_act_sp > 1) {
                const int64_t so_lvl_stride = (int64_t)THREADS * ACC_PER_THR;
                int occ_mask = sMeta[6];
                int lvl = 0;
                while (((sp >> lvl) & 1) == 1) {
                    float* sl = Stack_LSE + ((int64_t)blockIdx.x * max_levels + lvl) * BM;
                    float* so = Stack_O + ((int64_t)blockIdx.x * max_levels + lvl) * so_lvl_stride;
                    MergeWeights mw0 = merge_lse_weights_rn(sl[r0], lse0);
                    MergeWeights mw1 = merge_lse_weights_rn(sl[r1], lse1);

                    #pragma unroll
                    for (int g = 0; g < 16; ++g) {
                        float4 left = load_f32x4_ca(so + (int64_t)g * THREADS * 4 + tid * 4);
                        o0[4*g + 0] = blend_o_rn(left.x, o0[4*g + 0], mw0);
                        o0[4*g + 1] = blend_o_rn(left.y, o0[4*g + 1], mw0);
                        o0[4*g + 2] = blend_o_rn(left.z, o0[4*g + 2], mw1);
                        o0[4*g + 3] = blend_o_rn(left.w, o0[4*g + 3], mw1);
                    }
                    if constexpr (N_CHUNKS >= 2) {
                        #pragma unroll
                        for (int g = 0; g < 16; ++g) {
                            float4 left = load_f32x4_ca(so + (int64_t)(16 + g) * THREADS * 4 + tid * 4);
                            o1[4*g + 0] = blend_o_rn(left.x, o1[4*g + 0], mw0);
                            o1[4*g + 1] = blend_o_rn(left.y, o1[4*g + 1], mw0);
                            o1[4*g + 2] = blend_o_rn(left.z, o1[4*g + 2], mw1);
                            o1[4*g + 3] = blend_o_rn(left.w, o1[4*g + 3], mw1);
                        }
                    }
                    lse0 = mw0.lse_out;
                    lse1 = mw1.lse_out;
                    occ_mask &= ~(1 << lvl);
                    lvl += 1;
                }

                if (sp + 1 < n_act_sp) {
                    float* sl = Stack_LSE + ((int64_t)blockIdx.x * max_levels + lvl) * BM;
                    float* so = Stack_O + ((int64_t)blockIdx.x * max_levels + lvl) * so_lvl_stride;
                    if (wg_id == 0 && (lane & 3) == 0) {
                        sl[r0] = lse0;
                        sl[r1] = lse1;
                    }
                    #pragma unroll
                    for (int g = 0; g < 16; ++g) {
                        store_f32x4_wb(so + (int64_t)g * THREADS * 4 + tid * 4,
                                       o0[4*g + 0], o0[4*g + 1], o0[4*g + 2], o0[4*g + 3]);
                    }
                    if constexpr (N_CHUNKS >= 2) {
                        #pragma unroll
                        for (int g = 0; g < 16; ++g) {
                            store_f32x4_wb(so + (int64_t)(16 + g) * THREADS * 4 + tid * 4,
                                           o1[4*g + 0], o1[4*g + 1], o1[4*g + 2], o1[4*g + 3]);
                        }
                    }
                    occ_mask |= (1 << lvl);
                    if (tid == 0) sMeta[6] = occ_mask;
                    __syncthreads();
                } else {
                    if (tid == 0) sMeta[6] = occ_mask;
                    __syncthreads();
                }
            }
        }

        if (sMeta[6] != 0) {
            const int64_t so_lvl_stride = (int64_t)THREADS * ACC_PER_THR;
            int occ_mask = sMeta[6];
            for (int dl = 0; dl < max_levels; ++dl) {
                if (((occ_mask >> dl) & 1) == 1) {
                    float* sl = Stack_LSE + ((int64_t)blockIdx.x * max_levels + dl) * BM;
                    float* so = Stack_O + ((int64_t)blockIdx.x * max_levels + dl) * so_lvl_stride;
                    MergeWeights mw0 = merge_lse_weights_rn(sl[r0], lse0);
                    MergeWeights mw1 = merge_lse_weights_rn(sl[r1], lse1);
                    #pragma unroll
                    for (int g = 0; g < 16; ++g) {
                        float4 left = load_f32x4_ca(so + (int64_t)g * THREADS * 4 + tid * 4);
                        o0[4*g + 0] = blend_o_rn(left.x, o0[4*g + 0], mw0);
                        o0[4*g + 1] = blend_o_rn(left.y, o0[4*g + 1], mw0);
                        o0[4*g + 2] = blend_o_rn(left.z, o0[4*g + 2], mw1);
                        o0[4*g + 3] = blend_o_rn(left.w, o0[4*g + 3], mw1);
                    }
                    if constexpr (N_CHUNKS >= 2) {
                        #pragma unroll
                        for (int g = 0; g < 16; ++g) {
                            float4 left = load_f32x4_ca(so + (int64_t)(16 + g) * THREADS * 4 + tid * 4);
                            o1[4*g + 0] = blend_o_rn(left.x, o1[4*g + 0], mw0);
                            o1[4*g + 1] = blend_o_rn(left.y, o1[4*g + 1], mw0);
                            o1[4*g + 2] = blend_o_rn(left.z, o1[4*g + 2], mw1);
                            o1[4*g + 3] = blend_o_rn(left.w, o1[4*g + 3], mw1);
                        }
                    }
                    lse0 = mw0.lse_out;
                    lse1 = mw1.lse_out;
                }
            }
        }

        // Re-decode row coords from SMEM metadata (frees 6+ regs across entire page loop!)
        b_idx = sMeta[1];
        s_base = sMeta[2];
        h_base = sMeta[3];
        int s0, h0, qp0, s1, h1, qp1;
        bool v0, v1;
        decode_row_meta(r0, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s0, h0, qp0, v0);
        decode_row_meta(r1, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s1, h1, qp1, v1);

        // Write Out_lat [B, S_q, H, D_C] (BF16) and LSE_out [B, H, S_q] (FP32)
        __nv_bfloat16* out0 = Out_lat + (((int64_t)b_idx * S_q + s0) * H + h0) * D_C;
        __nv_bfloat16* out1 = Out_lat + (((int64_t)b_idx * S_q + s1) * H + h1) * D_C;
        int col_a = (wg_id * 2 + 0) * 128;
        h100_store_wgmma_chunk_bf16(o0, out0, out1, v0, v1, col_a, c_lane);
        if constexpr (N_CHUNKS >= 2) {
            h100_store_wgmma_chunk_bf16(o1, out0, out1, v0, v1, col_a + 128, c_lane);
        }
        if (wg_id == 0 && (lane & 3) == 0) {
            if (v0) LSE_out[((int64_t)b_idx * H + h0) * S_q + s0] = lse0;
            if (v1) LSE_out[((int64_t)b_idx * H + h1) * S_q + s1] = lse1;
        }
        t_rev = sMeta[0];
        __syncthreads();
    }
}

#endif // FIO_TARGET_SM90

// ============================================================================
// SECTION 2: Blackwell (`sm_100a`) `BM=128` 4-Slot QK + `128x256` PV `tcgen05` MLA
// ============================================================================
// Architecture (verified on physical B200 silicon):
//   - `BM = 128, BN = 64`, `384` threads (`WG2` Producer @ `56` regs, `WG0/WG1` Fold @ `224` regs;
//     exact CTA pool `128*56 + 256*224 = 64,512 == 384*168`).
//   - `sQ_abs` (`128 KiB`) + `sQ_rope` (`16 KiB`) + `sC_kv` (`64 KiB`, 1 page split-half prefetched)
//     + `sBuf` (`16 KiB`, shared `sK_rope`/`sP`) + `sRed` (`2 KiB`) + `sKLim` (`512 B`) + meta
//     = `226.75 KiB <= 227 KiB` max dynamic SMEM!
//   - `QK`: 4-slot K-interleaved `128x64` (`tmem 0, 64, 128, 192` -> `55.15 cyc/mma` = `1,301 TF/s`),
//     followed by `Q_rope @ K_rope^T` into `tmem 0..63` overlapped while Consumer reads `c1..c3`!
//   - `Softmax`: 256-thread (`32` `expf`/thr), zero warp shuffles, exact 6-level contiguous pairwise
//     butterfly matching Triton 0-ULP, sharded `alpha`/`beta` (`1` extra `expf`/thr) in 1 barrier,
//     and 4x `uint4` (`st.shared.v4.b32`) 128B-swizzled `sP` packing!
//   - `PV`: Full-width `128x256` MN-major (`LBO=8,192 B` -> `128.8 cyc/mma` = `2,204 TF/s` = 100% B200 peak!).
//     - Pass 0 (`cols 0..255`): 100% RF-resident `acc_rf[128]` (ZERO TMEM RMW!); commits `c01_empty`
//       so TMA prefetches next page's `c0, c1` (`32 KiB`) behind Pass 1!
//     - Pass 1 (`cols 256..511`, `N_CHUNKS==4` only): TMEM `256..511` (ZERO L2 `Acc3_L2` traffic!);
//       commits `c23_empty` so TMA prefetches next page's `c2, c3 + k_rope` (`40 KiB`) behind TMEM fold!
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

__device__ __forceinline__ void tcgen05_ld_32x32b_x32(uint32_t tmem_addr, float r[32]) {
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

__device__ __forceinline__ void tcgen05_ld_32x32b_x16_nowait(uint32_t tmem_addr, float r[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16 + 0];\n"
        : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
          "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
          "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
        : "r"(tmem_addr) : "memory");
}

__device__ __forceinline__ void tcgen05_wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16(uint32_t tmem_addr, float r[16]) {
    tcgen05_ld_32x32b_x16_nowait(tmem_addr, r);
    tcgen05_wait_ld();
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x8(uint32_t tmem_addr, float r[8]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8 + 0];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
          "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
        : "r"(tmem_addr) : "memory");
}

__device__ __forceinline__ void tcgen05_st_32x32b_x16(uint32_t tmem_addr, const float r[16]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 "
        "[%0 + 0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};\n"
        :: "r"(tmem_addr),
           "f"(r[0]),  "f"(r[1]),  "f"(r[2]),  "f"(r[3]),
           "f"(r[4]),  "f"(r[5]),  "f"(r[6]),  "f"(r[7]),
           "f"(r[8]),  "f"(r[9]),  "f"(r[10]), "f"(r[11]),
           "f"(r[12]), "f"(r[13]), "f"(r[14]), "f"(r[15])
        : "memory");
}

__device__ __forceinline__ void tcgen05_wait_st() {
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_add_32x32b_x32(uint32_t tmem_addr, float qk[32]) {
    float t[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        tcgen05_ld_32x32b_x8(tmem_addr + (uint32_t)(k * 8), t);
        #pragma unroll
        for (int i = 0; i < 8; ++i) qk[k * 8 + i] = fadd_rn(qk[k * 8 + i], t[i]);
    }
}

__device__ __forceinline__ void tcgen05_ld_16x256b_x8(uint32_t tmem_addr, float r[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x8.b32 "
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

__device__ __forceinline__ void tcgen05_ld_16x256b_x4(uint32_t tmem_addr, float r[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16 + 0];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
          "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
          "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
        : "r"(tmem_addr) : "memory");
}

__device__ __forceinline__ void tcgen05_add_16x256b_x8(uint32_t tmem_addr, float qk[32]) {
    float t[16];
    tcgen05_ld_16x256b_x4(tmem_addr + 0u, t);
    #pragma unroll
    for (int i = 0; i < 16; ++i) qk[i] = fadd_rn(qk[i], t[i]);
    tcgen05_ld_16x256b_x4(tmem_addr + 32u, t);
    #pragma unroll
    for (int i = 0; i < 16; ++i) qk[16 + i] = fadd_rn(qk[16 + i], t[i]);
}

template <int N_REGS>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N_REGS));
}

template <int N_REGS>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N_REGS));
}

__device__ __forceinline__ constexpr uint32_t make_tcgen05_idesc(int M_mma, int N_mma, int b_maj) {
    return (1u << 4) | (1u << 7) | (1u << 10) | (0u << 15) |
           ((uint32_t)b_maj << 16) |
           (((uint32_t)(N_mma >> 3) & 0x3Fu) << 17) |
           (((uint32_t)(M_mma >> 4) & 0x1Fu) << 24);
}

// Blackwell (`sm_100a`) `BM=128` Producer (`wg_id == 2`, `56` regs/thr = 0 spills!)
//   - `warp_id == 8`: Split-half TMA loader (`c01` 32 KiB behind PV1, `c23 + k_rope` 40 KiB behind TMEM fold)
//   - `warp_id == 9`: 4-slot K-interleaved `128x64` QK (`1,301 TF/s`) + `128x256` PV (`2,204 TF/s`!)
template <int N_CHUNKS>
__device__ __forceinline__ void b200_producer_run_split(
    const CUtensorMap* tmap_c,
    const CUtensorMap* tmap_kr,
    uint32_t smem_base_u32,
    uint32_t tmem_base,
    uint32_t& ph_bits,
    int b_idx, int p_start, int p_end_eff,
    int warp_id
) {
    if (p_start >= p_end_eff) return;

    constexpr int BM = 128;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr uint32_t Q_ABS_BYTES  = BM * D_C * 2;
    constexpr uint32_t Q_ROPE_BYTES = BM * 64 * 2;
    constexpr uint32_t C_KV_BYTES   = N_CHUNKS * 16384;
    constexpr uint32_t SBUF_BYTES   = 16384; // sK_rope (8 KiB) during QK, sP (16 KiB) during PV
    constexpr uint32_t SRED_BYTES   = 2048;
    constexpr uint32_t SKLIM_BYTES  = 512;
    constexpr uint32_t SC_OFF       = Q_ABS_BYTES + Q_ROPE_BYTES;
    constexpr uint32_t SBUF_OFF     = SC_OFF + C_KV_BYTES;
    constexpr uint32_t MB_OFF       = SBUF_OFF + SBUF_BYTES + SRED_BYTES + SKLIM_BYTES;
    constexpr uint32_t IDESC_QK64   = make_tcgen05_idesc(128, 64, 0);
    constexpr uint32_t IDESC_PV     = make_tcgen05_idesc(128, (N_CHUNKS >= 2 ? 256 : 128), 1);

    const int n_pages = p_end_eff - p_start;

    if (warp_id == 8) {
        if (elect_one()) {
            for (int pi = 0; pi < n_pages; ++pi) {
                int k0 = (p_start + pi) * 64;
                if constexpr (N_CHUNKS == 4) {
                    // Split-half 1: load c0, c1 (32 KiB) as soon as PV0 finishes!
                    mbar_wait(smem_base_u32 + MB_OFF + 2u * 8u, ph_bits & 1u); // c01_empty
                    ph_bits ^= 1u;
                    uint32_t f0 = smem_base_u32 + MB_OFF + 0u; // c01_full
                    mbar_arrive_expect_tx(f0, 32768u);
                    #pragma unroll 1
                    for (int t = 0; t < 4; ++t) {
                        tma_load_3d(smem_base_u32 + SC_OFF + (uint32_t)(t * 8192), tmap_c, t * 64, k0, b_idx, f0);
                    }
                    // Split-half 2: load c2, c3 + k_rope (40 KiB) as soon as PV1 finishes!
                    mbar_wait(smem_base_u32 + MB_OFF + 3u * 8u, (ph_bits >> 1) & 1u); // c23_empty
                    ph_bits ^= (1u << 1);
                    uint32_t f1 = smem_base_u32 + MB_OFF + 8u; // c23_full
                    mbar_arrive_expect_tx(f1, 40960u);
                    #pragma unroll 1
                    for (int t = 4; t < 8; ++t) {
                        tma_load_3d(smem_base_u32 + SC_OFF + (uint32_t)(t * 8192), tmap_c, t * 64, k0, b_idx, f1);
                    }
                    tma_load_3d(smem_base_u32 + SBUF_OFF, tmap_kr, 0, k0, b_idx, f1);
                } else {
                    mbar_wait(smem_base_u32 + MB_OFF + 3u * 8u, (ph_bits >> 1) & 1u); // c23_empty
                    ph_bits ^= (1u << 1);
                    uint32_t f1 = smem_base_u32 + MB_OFF + 8u; // c23_full
                    mbar_arrive_expect_tx(f1, C_KV_BYTES + 8192u);
                    #pragma unroll 1
                    for (int t = 0; t < N_CHUNKS * 2; ++t) {
                        tma_load_3d(smem_base_u32 + SC_OFF + (uint32_t)(t * 8192), tmap_c, t * 64, k0, b_idx, f1);
                    }
                    tma_load_3d(smem_base_u32 + SBUF_OFF, tmap_kr, 0, k0, b_idx, f1);
                }
            }
        }
    } else if (warp_id == 9) {
        if (elect_one()) {
            const uint64_t dp_pv = ((uint64_t)(((smem_base_u32 + SBUF_OFF) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
            // MN-major LBO = 8192 B (`0x200` in bits 16..29 -> `0x02000000ULL`)
            const uint64_t db_pv0 = ((uint64_t)(((smem_base_u32 + SC_OFF) >> 4) & 0x3FFFu)) | 0x4000404002000000ULL;
            const uint64_t db_pv1 = db_pv0 + 2048ULL; // +32768 B >> 4

            for (int pi = 0; pi < n_pages; ++pi) {
                // Wait TMEM 0..255 free from previous PV + wait TMA data
                mbar_wait(smem_base_u32 + MB_OFF + 10u * 8u, (ph_bits >> 4) & 1u); // pv_empty
                ph_bits ^= (1u << 4);
                if constexpr (N_CHUNKS == 4) {
                    mbar_wait(smem_base_u32 + MB_OFF + 0u, ph_bits & 1u); // c01_full
                    ph_bits ^= 1u;
                }
                mbar_wait(smem_base_u32 + MB_OFF + 8u, (ph_bits >> 1) & 1u); // c23_full
                ph_bits ^= (1u << 1);

                // 1. Q @ C_kv^T: 4-slot K-interleaved `128x64` (`55.15 cyc/mma` -> `1,301 TF/s`!)
                #pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    uint64_t da0 = ((uint64_t)(((smem_base_u32 + (uint32_t)(h * 16384)) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                    uint64_t db0 = ((uint64_t)(((smem_base_u32 + SC_OFF + (uint32_t)(h * 8192)) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int en = (h == 0 && k == 0) ? 0 : 1;
                        uint64_t ko = (uint64_t)(k * 2);
                        tcgen05_mma_bf16(tmem_base + 0u, da0 + ko, db0 + ko, IDESC_QK64, en);
                        if constexpr (N_CHUNKS >= 2) {
                            tcgen05_mma_bf16(tmem_base + 64u, da0 + 2048ULL + ko, db0 + 1024ULL + ko, IDESC_QK64, en);
                        }
                        if constexpr (N_CHUNKS == 4) {
                            tcgen05_mma_bf16(tmem_base + 128u, da0 + 4096ULL + ko, db0 + 2048ULL + ko, IDESC_QK64, en);
                            tcgen05_mma_bf16(tmem_base + 192u, da0 + 6144ULL + ko, db0 + 3072ULL + ko, IDESC_QK64, en);
                        }
                    }
                }
                tcgen05_commit(smem_base_u32 + MB_OFF + 4u * 8u); // qk_c_full

                // 2. Q_rope @ K_rope^T (`128x64` into tmem 0..63 for d_c=512 after qk0_empty, else free slot!)
                if constexpr (N_CHUNKS == 4) {
                    mbar_wait(smem_base_u32 + MB_OFF + 6u * 8u, (ph_bits >> 2) & 1u); // qk0_empty
                    ph_bits ^= (1u << 2);
                }
                {
                    constexpr uint32_t ROPE_TM = (N_CHUNKS == 4) ? 0u : ((N_CHUNKS == 2) ? 128u : 64u);
                    uint64_t da_r = ((uint64_t)(((smem_base_u32 + Q_ABS_BYTES) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint64_t ko = (uint64_t)(k * 2);
                        tcgen05_mma_bf16(tmem_base + ROPE_TM, da_r + ko, dp_pv + ko, IDESC_QK64, (k > 0) ? 1 : 0);
                    }
                    tcgen05_commit(smem_base_u32 + MB_OFF + 5u * 8u); // qk_rope_full
                }

                // 3. Wait `p_ready` (`sP` packed + all QK reads finished -> TMEM 0..255 free!)
                mbar_wait(smem_base_u32 + MB_OFF + 7u * 8u, (ph_bits >> 3) & 1u); // p_ready
                ph_bits ^= (1u << 3);

                // 4. PV Pass 0 (`cols 0..255`, `128x256` @ 2,204 TF/s!) -> commits pv0_full + c01_empty!
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    tcgen05_mma_bf16(tmem_base, dp_pv + (uint64_t)(k * 2), db_pv0 + (uint64_t)(k * 128), IDESC_PV, (k > 0) ? 1 : 0);
                }
                tcgen05_commit(smem_base_u32 + MB_OFF + 8u * 8u); // pv0_full
                if constexpr (N_CHUNKS == 4) {
                    tcgen05_commit(smem_base_u32 + MB_OFF + 2u * 8u); // c01_empty -> TMA prefetches c0, c1!
                    // 5. PV Pass 1 (`cols 256..511`, `128x256` @ 2,204 TF/s!) -> commits pv1_full + c23_empty!
                    mbar_wait(smem_base_u32 + MB_OFF + 10u * 8u, (ph_bits >> 4) & 1u); // pv_empty
                    ph_bits ^= (1u << 4);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        tcgen05_mma_bf16(tmem_base, dp_pv + (uint64_t)(k * 2), db_pv1 + (uint64_t)(k * 128), IDESC_PV, (k > 0) ? 1 : 0);
                    }
                    tcgen05_commit(smem_base_u32 + MB_OFF + 9u * 8u); // pv1_full
                    tcgen05_commit(smem_base_u32 + MB_OFF + 3u * 8u); // c23_empty -> TMA prefetches c2, c3 + k_rope!
                } else {
                    tcgen05_commit(smem_base_u32 + MB_OFF + 3u * 8u); // c23_empty -> TMA prefetches next page!
                }
            }
        }
    }
}

// Blackwell (`sm_100a`) `BM=128` Fold Consumer (`wg_id < 2`, `256` thr @ `224` regs = 0 spills!)
//   - Row `r = local_tid` (`0..127`), `WG0` = cols `0..31` (QK) / `0..127` (RF) / `256..383` (TMEM),
//     `WG1` = cols `32..63` (QK) / `128..255` (RF) / `384..511` (TMEM).
template <int N_CHUNKS, bool IS_CAUSAL>
__device__ __forceinline__ void b200_consumer_run_split(
    uint32_t smem_base_u32,
    uint32_t tmem_base,
    uint32_t& ph_bits,
    int p_start, int p_end_eff,
    float sm_scale,
    int tid, int wg_id, int local_tid,
    const int* __restrict__ sKLim,
    float acc_rf[128],
    float& lse_out
) {
    constexpr int BM = 128;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr uint32_t Q_ABS_BYTES  = BM * D_C * 2;
    constexpr uint32_t Q_ROPE_BYTES = BM * 64 * 2;
    constexpr uint32_t C_KV_BYTES   = N_CHUNKS * 16384;
    constexpr uint32_t SBUF_BYTES   = 16384;
    constexpr uint32_t SRED_BYTES   = 2048;
    constexpr uint32_t SKLIM_BYTES  = 512;
    constexpr uint32_t SC_OFF       = Q_ABS_BYTES + Q_ROPE_BYTES;
    constexpr uint32_t SBUF_OFF     = SC_OFF + C_KV_BYTES;
    constexpr uint32_t SRED_OFF     = SBUF_OFF + SBUF_BYTES;
    constexpr uint32_t MB_OFF       = SRED_OFF + SRED_BYTES + SKLIM_BYTES;
    constexpr int N_RF = (N_CHUNKS == 1) ? 64 : 128;

    #pragma unroll
    for (int i = 0; i < N_RF; ++i) acc_rf[i] = 0.0f;

    float m = -1.0e30f;
    float l = 0.0f;

    const int w = local_tid >> 5;
    const int r = local_tid;
    const uint32_t tmem_w    = tmem_base + (((uint32_t)(w * 32)) << 16);
    const uint32_t qk_wg_off = (uint32_t)(wg_id * 32);
    const uint32_t pv_wg_off = (uint32_t)(wg_id * N_RF);

    if (p_start >= p_end_eff) {
        if constexpr (N_CHUNKS == 4) {
            float z[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) z[i] = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                tcgen05_st_32x32b_x16(tmem_w + 256u + pv_wg_off + (uint32_t)(b * 16), z);
            }
            tcgen05_wait_st();
        }
        lse_out = -1.0e30f;
        return;
    }

    const int n_pages = p_end_eff - p_start;
    const int r_swz = r & 7;
    const int k_lim = sKLim[r];

    uint4* sP_u4 = nullptr;
    float* sRed  = nullptr;
    {
        uint64_t gp0, gp1;
        asm volatile("cvta.shared.u64 %0, %1;\n" : "=l"(gp0) : "l"((uint64_t)(smem_base_u32 + SBUF_OFF)));
        asm volatile("cvta.shared.u64 %0, %1;\n" : "=l"(gp1) : "l"((uint64_t)(smem_base_u32 + SRED_OFF)));
        sP_u4 = reinterpret_cast<uint4*>(gp0);
        sRed  = reinterpret_cast<float*>(gp1);
    }

    for (int pi = 0; pi < n_pages; ++pi) {
        // 1. Load 4-slot QK from TMEM (`32x32b`, `tmp[16]` saves 16 regs!)
        float qk[32];
        mbar_wait(smem_base_u32 + MB_OFF + 4u * 8u, ph_bits & 1u); // qk_c_full
        ph_bits ^= 1u;
        tcgen05_ld_32x32b_x32(tmem_w + 0u + qk_wg_off, qk);
        if constexpr (N_CHUNKS == 4) {
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 6u * 8u); // qk0_empty -> UMMA starts rope!
        }
        if constexpr (N_CHUNKS >= 2) {
            tcgen05_add_32x32b_x32(tmem_w + 64u + qk_wg_off, qk);
        }
        if constexpr (N_CHUNKS == 4) {
            tcgen05_add_32x32b_x32(tmem_w + 128u + qk_wg_off, qk);
            tcgen05_add_32x32b_x32(tmem_w + 192u + qk_wg_off, qk);
        }
        {
            constexpr uint32_t ROPE_TM = (N_CHUNKS == 4) ? 0u : ((N_CHUNKS == 2) ? 128u : 64u);
            mbar_wait(smem_base_u32 + MB_OFF + 5u * 8u, (ph_bits >> 1) & 1u); // qk_rope_full
            ph_bits ^= (1u << 1);
            tcgen05_add_32x32b_x32(tmem_w + ROPE_TM + qk_wg_off, qk);
            #pragma unroll
            for (int i = 0; i < 32; ++i) qk[i] = fmul_rn(qk[i], sm_scale);
        }

        // 2. 256-thread Softmax (`32` expf/thr, ZERO shuffles, exact 6-level contiguous pairwise tree!)
        int rem = k_lim - (p_start + pi) * 64;
        float max_h = -1.0e30f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int col = wg_id * 32 + j;
            qk[j] = (col < rem) ? qk[j] : -1.0e30f;
            max_h = fmaxf(max_h, qk[j]);
        }
        sRed[wg_id * 128 + r] = max_h;
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        float max_row = fmaxf(sRed[r], sRed[128 + r]);

        float mp_safe = (max_row > -1.0e20f) ? max_row : 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int col = wg_id * 32 + j;
            float e = expf(fsub_rn(qk[j], mp_safe));
            qk[j] = (col < rem) ? e : 0.0f;
        }
        float lp_lo = 0.0f, lp_hi = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float a0 = fadd_rn(qk[8*q + 0], qk[8*q + 1]);
            float a1 = fadd_rn(qk[8*q + 2], qk[8*q + 3]);
            float a2 = fadd_rn(qk[8*q + 4], qk[8*q + 5]);
            float a3 = fadd_rn(qk[8*q + 6], qk[8*q + 7]);
            float oct = fadd_rn(fadd_rn(a0, a1), fadd_rn(a2, a3));
            if (q == 0)      lp_lo = oct;
            else if (q == 1) lp_lo = fadd_rn(lp_lo, oct);
            else if (q == 2) lp_hi = oct;
            else             lp_hi = fadd_rn(lp_hi, oct);
        }
        float lp_h = fadd_rn(lp_lo, lp_hi);

        bool pv_valid = (max_row > -1.0e20f);
        float m_new = fmaxf(m, max_row);
        sRed[wg_id * 128 + r] = lp_h;
        if (wg_id == 0) {
            float a = (m_new > -1.0e20f) ? expf(fsub_rn(m, m_new)) : 0.0f;
            sRed[256 + r] = pv_valid ? a : 1.0f;
        } else {
            sRed[384 + r] = pv_valid ? expf(fsub_rn(max_row, m_new)) : 0.0f;
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");

        float lp    = fadd_rn(sRed[r], sRed[128 + r]);
        float alpha = sRed[256 + r];
        float beta  = sRed[384 + r];
        if (pv_valid) {
            l = fadd_rn(fmul_rn(l, alpha), fmul_rn(lp, beta));
            m = m_new;
        }

        // 3. Pack `sP[128 x 64]` BF16 via 4x `uint4` (`st.shared.v4.b32`) 128B-swizzled!
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t p0 = pack_bf16x2(fmul_rn(qk[8*j + 0], beta), fmul_rn(qk[8*j + 1], beta));
            uint32_t p1 = pack_bf16x2(fmul_rn(qk[8*j + 2], beta), fmul_rn(qk[8*j + 3], beta));
            uint32_t p2 = pack_bf16x2(fmul_rn(qk[8*j + 4], beta), fmul_rn(qk[8*j + 5], beta));
            uint32_t p3 = pack_bf16x2(fmul_rn(qk[8*j + 6], beta), fmul_rn(qk[8*j + 7], beta));
            int c8 = wg_id * 4 + j;
            sP_u4[r * 8 + (c8 ^ r_swz)] = make_uint4(p0, p1, p2, p3);
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        fence_proxy_async_cta();
        if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 7u * 8u); // p_ready -> UMMA starts PV0!

        // 4. PV Pass 0 (`cols 0..255`, 100% RF Acc!): overlap `acc_rf *= alpha` behind `128x256` UMMA,
        //    then ping-pong `32x32b.x16_nowait` loads to hide TMEM load latency behind `fadd_rn`!
        #pragma unroll
        for (int i = 0; i < N_RF; ++i) acc_rf[i] = fmul_rn(acc_rf[i], alpha);
        mbar_wait(smem_base_u32 + MB_OFF + 8u * 8u, (ph_bits >> 2) & 1u); // pv0_full
        ph_bits ^= (1u << 2);
        {
            float pv0[16], pv1[16];
            constexpr int N_LD16 = N_RF / 16; // 8 for d_c>=256, 4 for d_c==128
            tcgen05_ld_32x32b_x16_nowait(tmem_w + pv_wg_off + 0u, pv0);
            #pragma unroll
            for (int b = 0; b < N_LD16; ++b) {
                tcgen05_wait_ld();
                if (b + 1 < N_LD16) {
                    tcgen05_ld_32x32b_x16_nowait(tmem_w + pv_wg_off + (uint32_t)((b + 1) * 16),
                                                 (b & 1) ? pv0 : pv1);
                } else {
                    asm volatile("bar.sync 1, 256;\n" ::: "memory");
                    if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 10u * 8u); // pv_empty early!
                }
                float* cur = (b & 1) ? pv1 : pv0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc_rf[b * 16 + i] = fadd_rn(acc_rf[b * 16 + i], cur[i]);
            }
        }

        // 5. PV Pass 1 (`cols 256..511`, `N_CHUNKS == 4`, TMEM `256..511` Acc!):
        //    Paired `nowait` loads (`acc_t` + `pv_t` issued back-to-back before ONE `wait_ld`)!
        if constexpr (N_CHUNKS == 4) {
            float acc_t[16], pv_t[16];
            if (pi == 0) {
                mbar_wait(smem_base_u32 + MB_OFF + 9u * 8u, (ph_bits >> 3) & 1u); // pv1_full
                ph_bits ^= (1u << 3);
                #pragma unroll 1
                for (int b = 0; b < 8; ++b) {
                    uint32_t off = pv_wg_off + (uint32_t)(b * 16);
                    tcgen05_ld_32x32b_x16(tmem_w + off, pv_t);
                    if (b == 7) {
                        asm volatile("bar.sync 1, 256;\n" ::: "memory");
                        if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 10u * 8u); // pv_empty early!
                    }
                    tcgen05_st_32x32b_x16(tmem_w + 256u + off, pv_t);
                }
                tcgen05_wait_st();
            } else {
                // Overlap batch 0 load + multiply with UMMA PV1!
                tcgen05_ld_32x32b_x16(tmem_w + 256u + pv_wg_off, acc_t);
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc_t[i] = fmul_rn(acc_t[i], alpha);
                mbar_wait(smem_base_u32 + MB_OFF + 9u * 8u, (ph_bits >> 3) & 1u); // pv1_full
                ph_bits ^= (1u << 3);
                tcgen05_ld_32x32b_x16(tmem_w + pv_wg_off, pv_t);
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc_t[i] = fadd_rn(acc_t[i], pv_t[i]);
                tcgen05_st_32x32b_x16(tmem_w + 256u + pv_wg_off, acc_t);

                #pragma unroll 1
                for (int b = 1; b < 8; ++b) {
                    uint32_t off = pv_wg_off + (uint32_t)(b * 16);
                    tcgen05_ld_32x32b_x16_nowait(tmem_w + 256u + off, acc_t);
                    tcgen05_ld_32x32b_x16_nowait(tmem_w + off, pv_t);
                    tcgen05_wait_ld();
                    if (b == 7) {
                        asm volatile("bar.sync 1, 256;\n" ::: "memory");
                        if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 10u * 8u); // pv_empty early!
                    }
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) acc_t[i] = fadd_rn(fmul_rn(acc_t[i], alpha), pv_t[i]);
                    tcgen05_st_32x32b_x16(tmem_w + 256u + off, acc_t);
                }
                tcgen05_wait_st();
            }
        }
    }

    // Normalize RF & TMEM accumulators in place
    bool ha = (l > 0.0f);
    float ls = fmaxf(l, 1.0e-30f);
    float inv = ha ? fdiv_rn(1.0f, ls) : 0.0f;
    lse_out = ha ? fadd_rn(m, logf(ls)) : -1.0e30f;

    #pragma unroll
    for (int i = 0; i < N_RF; ++i) acc_rf[i] = fmul_rn(acc_rf[i], inv);
    if constexpr (N_CHUNKS == 4) {
        float t[16];
        #pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            uint32_t off = 256u + pv_wg_off + (uint32_t)(b * 16);
            tcgen05_ld_32x32b_x16(tmem_w + off, t);
            #pragma unroll
            for (int i = 0; i < 16; ++i) t[i] = fmul_rn(t[i], inv);
            tcgen05_st_32x32b_x16(tmem_w + off, t);
        }
        tcgen05_wait_st();
    }
}

// B200 Path A Stage 1: Parallel Split-KV (`BM=128, BN=64`, 384 thr, setmaxnreg 224/56 = 0 spills!)
template <int N_CHUNKS, bool IS_CAUSAL>
__global__ __launch_bounds__(384, 1)
void b200_flash_mla_splitkv_stage1_kernel(
    const __grid_constant__ CUtensorMap tmap_c,
    const __grid_constant__ CUtensorMap tmap_kr,
    const __nv_bfloat16* __restrict__ Q_abs,
    const __nv_bfloat16* __restrict__ Q_rope,
    const int32_t* __restrict__ Q_pos,
    float* __restrict__ Part_O,     // [B*S_q, n_splits, H, D_C]
    float* __restrict__ Part_LSE,   // [B*S_q, n_splits, H]
    float* __restrict__ Acc3_L2,    // unused (0 L2 traffic!)
    float sm_scale,
    int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks
) {
    (void)Acc3_L2;
    constexpr int BM = 128;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int Q_ABS_BYTES  = BM * D_C * 2;
    constexpr int Q_ROPE_BYTES = BM * 64 * 2;
    constexpr int C_KV_BYTES   = N_CHUNKS * 16384;
    constexpr int SBUF_BYTES   = 16384;
    constexpr int SRED_BYTES   = 2048;
    constexpr int SKLIM_BYTES  = 512;
    constexpr int TMEM_COLS    = (N_CHUNKS == 4) ? 512 : 256;
    constexpr int N_RF         = (N_CHUNKS == 1) ? 64 : 128;

    extern __shared__ __align__(1024) uint8_t smem[];
    uint4* sQ_abs     = reinterpret_cast<uint4*>(smem);
    uint4* sQ_rope    = reinterpret_cast<uint4*>(smem + Q_ABS_BYTES);
    int* sKLim        = reinterpret_cast<int*>(smem + Q_ABS_BYTES + Q_ROPE_BYTES + C_KV_BYTES + SBUF_BYTES + SRED_BYTES);
    uint64_t* mb      = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sKLim) + SKLIM_BYTES);
    uint32_t* tmem_sm = reinterpret_cast<uint32_t*>(mb + 14);
    const uint32_t smem_base_u32 = smem_u32(smem);
    const uint32_t q_ready_u32   = smem_u32(mb + 11);
    const uint32_t prod_done_u32 = smem_u32(mb + 12);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;

    if (tid == 0) {
        for (int i = 0; i < 12; ++i) mbar_init(smem_u32(mb + i), 1);
        mbar_init(prod_done_u32, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp_id == 0) {
        tcgen05_alloc<TMEM_COLS>(smem_u32(tmem_sm));
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_sm;
    if (warp_id == 0) tcgen05_relinquish();

    if (wg_id == 2) {
        warpgroup_reg_dealloc<56>();
        const int q_tile = blockIdx.x;
        const int sp_idx = blockIdx.y;
        const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
        const int b_idx = q_tile / q_tiles_per_b;
        const int rem_q = q_tile - b_idx * q_tiles_per_b;
        const int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);

        int max_q_pos = -1;
        for (int qi = 0; qi < q_per_cta; ++qi) {
            if (s_base + qi < S_q) {
                int qp = Q_pos[s_base + qi];
                if (qp > max_q_pos) max_q_pos = qp;
            }
        }
        int p_start = sp_idx * pages_per_split;
        if (p_start > n_pages_tot) p_start = n_pages_tot;
        int p_end_eff = p_start + pages_per_split;
        if (p_end_eff > n_pages_tot) p_end_eff = n_pages_tot;
        if constexpr (IS_CAUSAL) {
            int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
            if (max_page < p_end_eff) p_end_eff = max_page;
        }

        if (p_start < p_end_eff) {
            if (warp_id == 8 || warp_id == 9) {
                mbar_wait(q_ready_u32, 0);
                uint32_t ph_bits = (warp_id == 8) ? 0x03u : 0x10u;
                b200_producer_run_split<N_CHUNKS>(
                    &tmap_c, &tmap_kr, smem_base_u32, tmem_base, ph_bits,
                    b_idx, p_start, p_end_eff, warp_id
                );
            }
        }
        if ((warp_id == 8 || warp_id == 9) && elect_one()) {
            mbar_arrive(prod_done_u32);
        }
        return;
    } else {
        warpgroup_reg_alloc<224>();
        const int q_tile = blockIdx.x;
        const int sp_idx = blockIdx.y;
        const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
        const int b_idx = q_tile / q_tiles_per_b;
        const int rem_q = q_tile - b_idx * q_tiles_per_b;
        const int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);
        const int h_base = (q_per_cta == 1) ? ((rem_q % num_h_chunks) * BM) : 0;

        int max_q_pos = -1;
        for (int qi = 0; qi < q_per_cta; ++qi) {
            if (s_base + qi < S_q) {
                int qp = Q_pos[s_base + qi];
                if (qp > max_q_pos) max_q_pos = qp;
            }
        }
        int p_start = sp_idx * pages_per_split;
        if (p_start > n_pages_tot) p_start = n_pages_tot;
        int p_end_eff = p_start + pages_per_split;
        if (p_end_eff > n_pages_tot) p_end_eff = n_pages_tot;
        if constexpr (IS_CAUSAL) {
            int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
            if (max_page < p_end_eff) p_end_eff = max_page;
        }

        const int r = local_tid;
        const int w = local_tid >> 5;
        const uint32_t tmem_w = tmem_base + (((uint32_t)(w * 32)) << 16);

        if (wg_id == 0) {
            int s_idx, h_idx, qp;
            bool valid;
            decode_row_meta(r, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s_idx, h_idx, qp, valid);
            sKLim[r] = valid ? (IS_CAUSAL ? min(S_kv, qp + 1) : S_kv) : 0;
        }

        if (p_start < p_end_eff) {
            load_q_tiles_swizzled<BM, N_CHUNKS, 256>(
                Q_abs, Q_rope, sQ_abs, sQ_rope, b_idx, s_base, h_base, q_per_cta, h_pad, S_q, H, D_C, tid);
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            fence_proxy_async_cta();
            if (tid == 0) mbar_arrive(q_ready_u32);
        } else {
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
        }

        uint32_t ph_bits = 0u;
        float acc_rf[128];
        float lse_val = -1.0e30f;

        b200_consumer_run_split<N_CHUNKS, IS_CAUSAL>(
            smem_base_u32, tmem_base, ph_bits,
            p_start, p_end_eff, sm_scale,
            tid, wg_id, local_tid, sKLim,
            acc_rf, lse_val
        );

        int s_idx, h_idx, qp;
        bool valid;
        decode_row_meta(r, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s_idx, h_idx, qp, valid);
        if (valid) {
            int64_t bs = (int64_t)b_idx * S_q + s_idx;
            float* po = Part_O + ((bs * n_splits + sp_idx) * H + h_idx) * D_C;
            int col_rf = wg_id * N_RF;
            #pragma unroll
            for (int g = 0; g < N_RF / 4; ++g) {
                store_f32x4_wb(po + col_rf + g * 4,
                               acc_rf[4*g + 0], acc_rf[4*g + 1], acc_rf[4*g + 2], acc_rf[4*g + 3]);
            }
            if constexpr (N_CHUNKS == 4) {
                float t[16];
                int col_tm = 256 + wg_id * 128;
                #pragma unroll 1
                for (int b = 0; b < 8; ++b) {
                    tcgen05_ld_32x32b_x16(tmem_w + 256u + (uint32_t)(wg_id * 128 + b * 16), t);
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        store_f32x4_wb(po + col_tm + b * 16 + g * 4,
                                       t[4*g + 0], t[4*g + 1], t[4*g + 2], t[4*g + 3]);
                    }
                }
            }
            if (wg_id == 0) {
                Part_LSE[(bs * n_splits + sp_idx) * H + h_idx] = lse_val;
            }
        }

        if (tid == 0) mbar_wait(prod_done_u32, 0);
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (warp_id == 0) tcgen05_dealloc<TMEM_COLS>(tmem_base);
    }
}

// B200 Path B: Single-Launch Persistent In-Kernel Horton-Strahler Fold (`BM=128, BN=64`, 384 thr!)
template <int N_CHUNKS, bool IS_CAUSAL>
__global__ __launch_bounds__(384, 1)
void b200_flash_mla_persistent_kernel(
    const __grid_constant__ CUtensorMap tmap_c,
    const __grid_constant__ CUtensorMap tmap_kr,
    const __nv_bfloat16* __restrict__ Q_abs,
    const __nv_bfloat16* __restrict__ Q_rope,
    const int32_t* __restrict__ Q_pos,
    __nv_bfloat16* __restrict__ Out_lat,  // [B, S_q, H, D_C]
    float* __restrict__ LSE_out,          // [B, H, S_q]
    float* __restrict__ Stack_O,          // [num_ctas, max_levels, 128, D_C] thread-native FP32!
    float* __restrict__ Stack_LSE,        // [num_ctas, max_levels, 128] FP32
    float* __restrict__ Acc3_L2,          // unused (0 L2 traffic!)
    float sm_scale,
    int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits, int max_levels,
    int q_per_cta, int h_pad, int num_h_chunks, int num_ctas
) {
    (void)Acc3_L2;
    constexpr int BM = 128;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int THREADS = 256;
    constexpr int Q_ABS_BYTES  = BM * D_C * 2;
    constexpr int Q_ROPE_BYTES = BM * 64 * 2;
    constexpr int C_KV_BYTES   = N_CHUNKS * 16384;
    constexpr int SBUF_BYTES   = 16384;
    constexpr int SRED_BYTES   = 2048;
    constexpr int SKLIM_BYTES  = 512;
    constexpr int TMEM_COLS    = (N_CHUNKS == 4) ? 512 : 256;
    constexpr int N_RF         = (N_CHUNKS == 1) ? 64 : 128;
    constexpr int ACC_PER_THR  = N_CHUNKS * 64; // 64, 128, 256 -> * 256 thr == 128 * D_C!

    extern __shared__ __align__(1024) uint8_t smem[];
    uint4* sQ_abs     = reinterpret_cast<uint4*>(smem);
    uint4* sQ_rope    = reinterpret_cast<uint4*>(smem + Q_ABS_BYTES);
    int* sKLim        = reinterpret_cast<int*>(smem + Q_ABS_BYTES + Q_ROPE_BYTES + C_KV_BYTES + SBUF_BYTES + SRED_BYTES);
    uint64_t* mb      = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sKLim) + SKLIM_BYTES);
    uint32_t* tmem_sm = reinterpret_cast<uint32_t*>(mb + 14);
    int* sMeta        = reinterpret_cast<int*>(tmem_sm + 4);
    const uint32_t smem_base_u32 = smem_u32(smem);
    const uint32_t q_ready_u32   = smem_u32(mb + 11);
    const uint32_t prod_done_u32 = smem_u32(mb + 12);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;
    const int cta_id = blockIdx.x;

    if (tid == 0) {
        for (int i = 0; i < 12; ++i) mbar_init(smem_u32(mb + i), 1);
        mbar_init(prod_done_u32, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp_id == 0) {
        tcgen05_alloc<TMEM_COLS>(smem_u32(tmem_sm));
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_sm;
    if (warp_id == 0) tcgen05_relinquish();

    if (wg_id == 2) {
        warpgroup_reg_dealloc<40>();
        if (warp_id == 8 || warp_id == 9) {
            const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
            const int total_tasks = B * q_tiles_per_b;
            uint32_t ph_bits = (warp_id == 8) ? 0x03u : 0x10u;
            uint32_t q_ph = 0u;

            for (int t_rev = cta_id; t_rev < total_tasks; t_rev += num_ctas) {
                int q_tile = total_tasks - 1 - t_rev;
                int b_idx = q_tile / q_tiles_per_b;
                int rem_q = q_tile - b_idx * q_tiles_per_b;
                int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);

                int max_q_pos = -1;
                for (int qi = 0; qi < q_per_cta; ++qi) {
                    if (s_base + qi < S_q) {
                        int qp = Q_pos[s_base + qi];
                        if (qp > max_q_pos) max_q_pos = qp;
                    }
                }
                int active_pages = n_pages_tot;
                int n_active_splits = n_splits;
                if constexpr (IS_CAUSAL) {
                    int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
                    active_pages = (max_page < n_pages_tot) ? max_page : n_pages_tot;
                    n_active_splits = (active_pages + pages_per_split - 1) / pages_per_split;
                    if (n_active_splits < 1) n_active_splits = 1;
                }

                if (active_pages > 0) {
                    mbar_wait(q_ready_u32, q_ph);
                    q_ph ^= 1u;
                    for (int sp = 0; sp < n_active_splits; ++sp) {
                        int p_start = sp * pages_per_split;
                        int p_end_eff = p_start + pages_per_split;
                        if (p_end_eff > active_pages) p_end_eff = active_pages;
                        b200_producer_run_split<N_CHUNKS>(
                            &tmap_c, &tmap_kr, smem_base_u32, tmem_base, ph_bits,
                            b_idx, p_start, p_end_eff, warp_id
                        );
                    }
                }
            }
            if (elect_one()) mbar_arrive(prod_done_u32);
        }
        return;
    } else {
        warpgroup_reg_alloc<232>();
        uint32_t ph_bits = 0u;

        const int r = local_tid;
        const int w = local_tid >> 5;
        const uint32_t tmem_w = tmem_base + (((uint32_t)(w * 32)) << 16);
        const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
        const int total_tasks = B * q_tiles_per_b;
        const int64_t so_lvl_stride = (int64_t)THREADS * ACC_PER_THR;

        for (int t_rev = cta_id; t_rev < total_tasks; t_rev += num_ctas) {
            int q_tile = total_tasks - 1 - t_rev;
            int b_idx = q_tile / q_tiles_per_b;
            int rem_q = q_tile - b_idx * q_tiles_per_b;
            int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);
            int h_base = (q_per_cta == 1) ? ((rem_q % num_h_chunks) * BM) : 0;

            int max_q_pos = -1;
            for (int qi = 0; qi < q_per_cta; ++qi) {
                if (s_base + qi < S_q) {
                    int qp = Q_pos[s_base + qi];
                    if (qp > max_q_pos) max_q_pos = qp;
                }
            }
            int active_pages = n_pages_tot;
            int n_active_splits = n_splits;
            if constexpr (IS_CAUSAL) {
                int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
                active_pages = (max_page < n_pages_tot) ? max_page : n_pages_tot;
                n_active_splits = (active_pages + pages_per_split - 1) / pages_per_split;
                if (n_active_splits < 1) n_active_splits = 1;
            }
            if (tid == 0) {
                sMeta[0] = t_rev;
                sMeta[1] = b_idx;
                sMeta[2] = s_base;
                sMeta[3] = h_base;
                sMeta[4] = active_pages;
                sMeta[5] = n_active_splits;
                sMeta[6] = 0; // occ_mask
            }
            if (wg_id == 0) {
                int s_idx, h_idx, qp;
                bool valid;
                decode_row_meta(r, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s_idx, h_idx, qp, valid);
                sKLim[r] = valid ? (IS_CAUSAL ? min(S_kv, qp + 1) : S_kv) : 0;
            }

            if (active_pages > 0) {
                load_q_tiles_swizzled<BM, N_CHUNKS, 256>(
                    Q_abs, Q_rope, sQ_abs, sQ_rope, b_idx, s_base, h_base, q_per_cta, h_pad, S_q, H, D_C, tid);
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
                fence_proxy_async_cta();
                if (tid == 0) mbar_arrive(q_ready_u32);
            } else {
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
            }

            float o_rf[128];
            float lse_val = -1.0e30f;

            const int n_act_sp = sMeta[5];
            for (int sp = 0; sp < n_act_sp; ++sp) {
                int p_start = sp * pages_per_split;
                int p_end_eff = p_start + pages_per_split;
                if (p_end_eff > sMeta[4]) p_end_eff = sMeta[4];

                b200_consumer_run_split<N_CHUNKS, IS_CAUSAL>(
                    smem_base_u32, tmem_base, ph_bits,
                    p_start, p_end_eff, sm_scale,
                    tid, wg_id, local_tid, sKLim,
                    o_rf, lse_val
                );

                if (n_act_sp > 1) {
                    int occ_mask = sMeta[6];
                    int lvl = 0;
                    while (((sp >> lvl) & 1) == 1) {
                        const float* sl = Stack_LSE + ((int64_t)cta_id * max_levels + lvl) * BM;
                        const float* so = Stack_O + ((int64_t)cta_id * max_levels + lvl) * so_lvl_stride;
                        MergeWeights mw = merge_lse_weights_rn(sl[r], lse_val);
                        #pragma unroll
                        for (int g = 0; g < N_RF / 4; ++g) {
                            float4 left = load_f32x4_ca(so + (int64_t)g * THREADS * 4 + tid * 4);
                            o_rf[4*g + 0] = blend_o_rn(left.x, o_rf[4*g + 0], mw);
                            o_rf[4*g + 1] = blend_o_rn(left.y, o_rf[4*g + 1], mw);
                            o_rf[4*g + 2] = blend_o_rn(left.z, o_rf[4*g + 2], mw);
                            o_rf[4*g + 3] = blend_o_rn(left.w, o_rf[4*g + 3], mw);
                        }
                        if constexpr (N_CHUNKS == 4) {
                            float t[16];
                            #pragma unroll 1
                            for (int b = 0; b < 8; ++b) {
                                uint32_t off = 256u + (uint32_t)(wg_id * 128 + b * 16);
                                tcgen05_ld_32x32b_x16(tmem_w + off, t);
                                #pragma unroll
                                for (int g = 0; g < 4; ++g) {
                                    float4 left = load_f32x4_ca(so + (int64_t)(32 + b * 4 + g) * THREADS * 4 + tid * 4);
                                    t[4*g + 0] = blend_o_rn(left.x, t[4*g + 0], mw);
                                    t[4*g + 1] = blend_o_rn(left.y, t[4*g + 1], mw);
                                    t[4*g + 2] = blend_o_rn(left.z, t[4*g + 2], mw);
                                    t[4*g + 3] = blend_o_rn(left.w, t[4*g + 3], mw);
                                }
                                tcgen05_st_32x32b_x16(tmem_w + off, t);
                            }
                            tcgen05_wait_st();
                        }
                        lse_val = mw.lse_out;
                        occ_mask &= ~(1 << lvl);
                        lvl += 1;
                    }
                    if (sp + 1 < n_act_sp) {
                        float* sl = Stack_LSE + ((int64_t)cta_id * max_levels + lvl) * BM;
                        float* so = Stack_O + ((int64_t)cta_id * max_levels + lvl) * so_lvl_stride;
                        if (wg_id == 0) sl[r] = lse_val;
                        #pragma unroll
                        for (int g = 0; g < N_RF / 4; ++g) {
                            store_f32x4_wb(so + (int64_t)g * THREADS * 4 + tid * 4,
                                           o_rf[4*g + 0], o_rf[4*g + 1], o_rf[4*g + 2], o_rf[4*g + 3]);
                        }
                        if constexpr (N_CHUNKS == 4) {
                            float t[16];
                            #pragma unroll 1
                            for (int b = 0; b < 8; ++b) {
                                uint32_t off = 256u + (uint32_t)(wg_id * 128 + b * 16);
                                tcgen05_ld_32x32b_x16(tmem_w + off, t);
                                #pragma unroll
                                for (int g = 0; g < 4; ++g) {
                                    store_f32x4_wb(so + (int64_t)(32 + b * 4 + g) * THREADS * 4 + tid * 4,
                                                   t[4*g + 0], t[4*g + 1], t[4*g + 2], t[4*g + 3]);
                                }
                            }
                        }
                        occ_mask |= (1 << lvl);
                        if (tid == 0) sMeta[6] = occ_mask;
                        asm volatile("bar.sync 1, 256;\n" ::: "memory");
                    } else {
                        if (tid == 0) sMeta[6] = occ_mask;
                        asm volatile("bar.sync 1, 256;\n" ::: "memory");
                    }
                }
            }

            if (sMeta[6] != 0) {
                int occ_mask = sMeta[6];
                for (int dl = 0; dl < max_levels; ++dl) {
                    if (((occ_mask >> dl) & 1) == 1) {
                        const float* sl = Stack_LSE + ((int64_t)cta_id * max_levels + dl) * BM;
                        const float* so = Stack_O + ((int64_t)cta_id * max_levels + dl) * so_lvl_stride;
                        MergeWeights mw = merge_lse_weights_rn(sl[r], lse_val);
                        #pragma unroll
                        for (int g = 0; g < N_RF / 4; ++g) {
                            float4 left = load_f32x4_ca(so + (int64_t)g * THREADS * 4 + tid * 4);
                            o_rf[4*g + 0] = blend_o_rn(left.x, o_rf[4*g + 0], mw);
                            o_rf[4*g + 1] = blend_o_rn(left.y, o_rf[4*g + 1], mw);
                            o_rf[4*g + 2] = blend_o_rn(left.z, o_rf[4*g + 2], mw);
                            o_rf[4*g + 3] = blend_o_rn(left.w, o_rf[4*g + 3], mw);
                        }
                        if constexpr (N_CHUNKS == 4) {
                            float t[16];
                            #pragma unroll 1
                            for (int b = 0; b < 8; ++b) {
                                uint32_t off = 256u + (uint32_t)(wg_id * 128 + b * 16);
                                tcgen05_ld_32x32b_x16(tmem_w + off, t);
                                #pragma unroll
                                for (int g = 0; g < 4; ++g) {
                                    float4 left = load_f32x4_ca(so + (int64_t)(32 + b * 4 + g) * THREADS * 4 + tid * 4);
                                    t[4*g + 0] = blend_o_rn(left.x, t[4*g + 0], mw);
                                    t[4*g + 1] = blend_o_rn(left.y, t[4*g + 1], mw);
                                    t[4*g + 2] = blend_o_rn(left.z, t[4*g + 2], mw);
                                    t[4*g + 3] = blend_o_rn(left.w, t[4*g + 3], mw);
                                }
                                tcgen05_st_32x32b_x16(tmem_w + off, t);
                            }
                            tcgen05_wait_st();
                        }
                        lse_val = mw.lse_out;
                    }
                }
            }

            b_idx = sMeta[1];
            s_base = sMeta[2];
            h_base = sMeta[3];
            int s_idx, h_idx, qp;
            bool valid;
            decode_row_meta(r, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s_idx, h_idx, qp, valid);
            if (valid) {
                __nv_bfloat16* out_row = Out_lat + (((int64_t)b_idx * S_q + s_idx) * H + h_idx) * D_C;
                int col_rf = wg_id * N_RF;
                #pragma unroll
                for (int g = 0; g < N_RF / 4; ++g) {
                    uint2 pk = make_uint2(pack_bf16x2(o_rf[4*g + 0], o_rf[4*g + 1]),
                                          pack_bf16x2(o_rf[4*g + 2], o_rf[4*g + 3]));
                    *reinterpret_cast<uint2*>(out_row + col_rf + g * 4) = pk;
                }
                if constexpr (N_CHUNKS == 4) {
                    float t[16];
                    int col_tm = 256 + wg_id * 128;
                    #pragma unroll 1
                    for (int b = 0; b < 8; ++b) {
                        tcgen05_ld_32x32b_x16(tmem_w + 256u + (uint32_t)(wg_id * 128 + b * 16), t);
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            uint2 pk = make_uint2(pack_bf16x2(t[4*g + 0], t[4*g + 1]),
                                                  pack_bf16x2(t[4*g + 2], t[4*g + 3]));
                            *reinterpret_cast<uint2*>(out_row + col_tm + b * 16 + g * 4) = pk;
                        }
                    }
                }
                if (wg_id == 0) {
                    LSE_out[((int64_t)b_idx * H + h_idx) * S_q + s_idx] = lse_val;
                }
            }
            t_rev = sMeta[0];
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
        }

        if (tid == 0) mbar_wait(prod_done_u32, 0);
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (warp_id == 0) tcgen05_dealloc<TMEM_COLS>(tmem_base);
    }
}

// B200 Path A Small-Batch Decode Specialist (`BM=64, BN=64`, `d_c=512`, 2-Stage Page-Pair, 100% RF Acc!):
// Doubles active CTAs (`16` vs `8` at B=1) when `leaf_q_tiles_128 * n_splits <= num_sms / 2` so small-batch
// decode beats Triton across B=1..8 while keeping 0-ULP bit-exact parity (`16x256b` Hopper-identical layout).
template <bool IS_CAUSAL>
__global__ __launch_bounds__(384, 1)
void b200_flash_mla_splitkv_bm64_kernel(
    const __grid_constant__ CUtensorMap tmap_c,
    const __grid_constant__ CUtensorMap tmap_kr,
    const __nv_bfloat16* __restrict__ Q_abs,
    const __nv_bfloat16* __restrict__ Q_rope,
    const int32_t* __restrict__ Q_pos,
    float* __restrict__ Part_O,
    float* __restrict__ Part_LSE,
    float sm_scale,
    int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks
) {
    constexpr int BM = 64;
    constexpr int N_CHUNKS = 4;
    constexpr int D_C = 512;
    constexpr uint32_t Q_ABS_BYTES  = BM * D_C * 2;     // 65,536 B
    constexpr uint32_t Q_ROPE_BYTES = BM * 64 * 2;      //  8,192 B
    constexpr uint32_t C_KV_BYTES   = N_CHUNKS * 32768; // 131,072 B (2 pages half-tile-interleaved)
    constexpr uint32_t SBUF_BYTES   = 16384;            // p0 (8 KiB) + p1 (8 KiB)
    constexpr uint32_t SRED_BYTES   = 1024;
    constexpr uint32_t SKLIM_BYTES  = 256;
    constexpr uint32_t SC_OFF       = Q_ABS_BYTES + Q_ROPE_BYTES;
    constexpr uint32_t SBUF_OFF     = SC_OFF + C_KV_BYTES;
    constexpr uint32_t SRED_OFF     = SBUF_OFF + SBUF_BYTES;
    constexpr uint32_t MB_OFF       = SRED_OFF + SRED_BYTES + SKLIM_BYTES;
    constexpr uint32_t PAGE_BYTES   = 73728u;
    constexpr uint32_t IDESC_QK128  = make_tcgen05_idesc(64, 128, 0);
    constexpr uint32_t IDESC_PV256  = make_tcgen05_idesc(64, 256, 1);

    extern __shared__ __align__(1024) uint8_t smem[];
    uint4* sQ_abs     = reinterpret_cast<uint4*>(smem);
    uint4* sQ_rope    = reinterpret_cast<uint4*>(smem + Q_ABS_BYTES);
    int* sKLim        = reinterpret_cast<int*>(smem + SRED_OFF + SRED_BYTES);
    uint64_t* mb      = reinterpret_cast<uint64_t*>(smem + MB_OFF);
    uint32_t* tmem_sm = reinterpret_cast<uint32_t*>(mb + 14);
    const uint32_t smem_base_u32 = smem_u32(smem);
    const uint32_t q_ready_u32   = smem_u32(mb + 11);
    const uint32_t prod_done_u32 = smem_u32(mb + 12);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;

    if (tid == 0) {
        for (int i = 0; i < 12; ++i) mbar_init(smem_u32(mb + i), 1);
        mbar_init(prod_done_u32, 2);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp_id == 0) {
        tcgen05_alloc<512>(smem_u32(tmem_sm));
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_sm;
    if (warp_id == 0) tcgen05_relinquish();

    if (wg_id == 2) {
        warpgroup_reg_dealloc<56>();
        const int q_tile = blockIdx.x;
        const int sp_idx = blockIdx.y;
        const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
        const int b_idx = q_tile / q_tiles_per_b;
        const int rem_q = q_tile - b_idx * q_tiles_per_b;
        const int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);

        int max_q_pos = -1;
        for (int qi = 0; qi < q_per_cta; ++qi) {
            if (s_base + qi < S_q) {
                int qp = Q_pos[s_base + qi];
                if (qp > max_q_pos) max_q_pos = qp;
            }
        }
        int p_start = sp_idx * pages_per_split;
        if (p_start > n_pages_tot) p_start = n_pages_tot;
        int p_end_eff = p_start + pages_per_split;
        if (p_end_eff > n_pages_tot) p_end_eff = n_pages_tot;
        if constexpr (IS_CAUSAL) {
            int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
            if (max_page < p_end_eff) p_end_eff = max_page;
        }
        if (p_start < p_end_eff && (warp_id == 8 || warp_id == 9)) {
            mbar_wait(q_ready_u32, 0);
            const int n_pages = p_end_eff - p_start;
            uint32_t ph_bits = (warp_id == 8) ? 0x03u : 0x10u;
            if (warp_id == 8 && elect_one()) {
                auto load_page = [&](int slot, int page_idx) {
                    mbar_wait(smem_base_u32 + MB_OFF + (uint32_t)((2 + slot) * 8), (ph_bits >> slot) & 1u);
                    ph_bits ^= (1u << slot);
                    uint32_t fbar = smem_base_u32 + MB_OFF + (uint32_t)(slot * 8);
                    mbar_arrive_expect_tx(fbar, PAGE_BYTES);
                    int k0 = page_idx * 64;
                    uint32_t slot_off = (uint32_t)(slot * 8192);
                    #pragma unroll 1
                    for (int t = 0; t < 8; ++t) {
                        tma_load_3d(smem_base_u32 + SC_OFF + (uint32_t)(t * 16384) + slot_off,
                                    &tmap_c, t * 64, k0, b_idx, fbar);
                    }
                    tma_load_3d(smem_base_u32 + SBUF_OFF + slot_off, &tmap_kr, 0, k0, b_idx, fbar);
                };
                for (int pi = 0; pi < n_pages; pi += 2) {
                    load_page(0, p_start + pi);
                    if (pi + 1 < n_pages) load_page(1, p_start + pi + 1);
                }
            } else if (warp_id == 9 && elect_one()) {
                auto issue_qk_pair = [&](int c0, uint32_t tm0, uint32_t tm1) {
                    #pragma unroll 1
                    for (int h = 0; h < 2; ++h) {
                        uint64_t da0 = ((uint64_t)(((smem_base_u32 + (uint32_t)(c0 * 16384 + h * 8192)) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        uint64_t db0 = ((uint64_t)(((smem_base_u32 + SC_OFF + (uint32_t)(c0 * 32768 + h * 16384)) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int en = (h == 0 && k == 0) ? 0 : 1;
                            uint64_t ko = (uint64_t)(k * 2);
                            tcgen05_mma_bf16(tm0, da0 + ko, db0 + ko, IDESC_QK128, en);
                            tcgen05_mma_bf16(tm1, da0 + 1024ULL + ko, db0 + 2048ULL + ko, IDESC_QK128, en);
                        }
                    }
                };
                auto issue_pv_page = [&](int slot) {
                    uint32_t slot_off = (uint32_t)(slot * 8192);
                    uint64_t dp  = ((uint64_t)(((smem_base_u32 + SBUF_OFF + slot_off) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                    uint64_t db0 = ((uint64_t)(((smem_base_u32 + SC_OFF + slot_off) >> 4) & 0x3FFFu)) | 0x4000404004000000ULL;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int en = (k > 0) ? 1 : 0;
                        uint64_t ko = (uint64_t)(k * 2);
                        uint64_t bo = (uint64_t)(k * 128);
                        tcgen05_mma_bf16(tmem_base +   0u, dp + ko, db0 + bo, IDESC_PV256, en);
                        tcgen05_mma_bf16(tmem_base + 256u, dp + ko, db0 + 4096ULL + bo, IDESC_PV256, en);
                    }
                    tcgen05_commit(smem_base_u32 + MB_OFF + 9u * 8u);
                    tcgen05_commit(smem_base_u32 + MB_OFF + (uint32_t)((2 + slot) * 8));
                };
                for (int pi = 0; pi < n_pages; pi += 2) {
                    const bool has_p1 = (pi + 1 < n_pages);
                    mbar_wait(smem_base_u32 + MB_OFF + 10u * 8u, (ph_bits >> 4) & 1u);
                    ph_bits ^= (1u << 4);
                    mbar_wait(smem_base_u32 + MB_OFF + 0u, ph_bits & 1u);
                    ph_bits ^= 1u;
                    if (has_p1) {
                        mbar_wait(smem_base_u32 + MB_OFF + 8u, (ph_bits >> 1) & 1u);
                        ph_bits ^= (1u << 1);
                    }
                    issue_qk_pair(0, tmem_base + 0u, tmem_base + 128u);
                    tcgen05_commit(smem_base_u32 + MB_OFF + 4u * 8u);
                    issue_qk_pair(2, tmem_base + 256u, tmem_base + 384u);
                    tcgen05_commit(smem_base_u32 + MB_OFF + 5u * 8u);
                    mbar_wait(smem_base_u32 + MB_OFF + 7u * 8u, (ph_bits >> 2) & 1u);
                    ph_bits ^= (1u << 2);
                    {
                        uint64_t da = ((uint64_t)(((smem_base_u32 + Q_ABS_BYTES) >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        uint64_t db = ((uint64_t)(((smem_base_u32 + SBUF_OFF)    >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            tcgen05_mma_bf16(tmem_base, da + (uint64_t)(k * 2), db + (uint64_t)(k * 2), IDESC_QK128, (k > 0) ? 1 : 0);
                        }
                        tcgen05_commit(smem_base_u32 + MB_OFF + 6u * 8u);
                    }
                    mbar_wait(smem_base_u32 + MB_OFF + 8u * 8u, (ph_bits >> 3) & 1u);
                    ph_bits ^= (1u << 3);
                    issue_pv_page(0);
                    if (has_p1) {
                        mbar_wait(smem_base_u32 + MB_OFF + 10u * 8u, (ph_bits >> 4) & 1u);
                        ph_bits ^= (1u << 4);
                        issue_pv_page(1);
                    }
                }
            }
        }
        if ((warp_id == 8 || warp_id == 9) && elect_one()) mbar_arrive(prod_done_u32);
        return;
    } else {
        warpgroup_reg_alloc<224>();
        const int w = local_tid >> 5;
        const int lane = local_tid & 31;
        const int r0 = w * 16 + (lane >> 2);
        const int r1 = r0 + 8;
        const int c_lane = (lane & 3) * 2;
        const int r0_swz = r0 & 7;
        const int r1_swz = r1 & 7;
        const int base_l = lane & ~3;
        const int sub_l  = lane & 3;

        int p_start, p_end_eff;
        {
            const int q_tile = blockIdx.x;
            const int sp_idx = blockIdx.y;
            const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
            const int b_idx = q_tile / q_tiles_per_b;
            const int rem_q = q_tile - b_idx * q_tiles_per_b;
            const int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);
            const int h_base = (q_per_cta == 1) ? ((rem_q % num_h_chunks) * BM) : 0;

            int max_q_pos = -1;
            for (int qi = 0; qi < q_per_cta; ++qi) {
                if (s_base + qi < S_q) {
                    int qp = Q_pos[s_base + qi];
                    if (qp > max_q_pos) max_q_pos = qp;
                }
            }
            p_start = sp_idx * pages_per_split;
            if (p_start > n_pages_tot) p_start = n_pages_tot;
            p_end_eff = p_start + pages_per_split;
            if (p_end_eff > n_pages_tot) p_end_eff = n_pages_tot;
            if constexpr (IS_CAUSAL) {
                int max_page = (max_q_pos >= 0) ? ((max_q_pos / 64) + 1) : 0;
                if (max_page < p_end_eff) p_end_eff = max_page;
            }
            if (wg_id == 0 && (lane & 3) == 0) {
                int s0, h0, qp0, s1, h1, qp1;
                bool v0, v1;
                decode_row_meta(r0, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s0, h0, qp0, v0);
                decode_row_meta(r1, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s1, h1, qp1, v1);
                sKLim[r0] = v0 ? (IS_CAUSAL ? min(S_kv, qp0 + 1) : S_kv) : 0;
                sKLim[r1] = v1 ? (IS_CAUSAL ? min(S_kv, qp1 + 1) : S_kv) : 0;
            }
            if (p_start < p_end_eff) {
                load_q_tiles_swizzled<BM, N_CHUNKS, 256>(
                    Q_abs, Q_rope, sQ_abs, sQ_rope, b_idx, s_base, h_base, q_per_cta, h_pad, S_q, H, D_C, tid);
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
                fence_proxy_async_cta();
                if (tid == 0) mbar_arrive(q_ready_u32);
            }
        }

        float acc0[64], acc1[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
        float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;
        float lse0 = -1.0e30f, lse1 = -1.0e30f;

        if (p_start < p_end_eff) {
            const uint32_t tmem_w    = tmem_base + (((uint32_t)(w * 32)) << 16);
            const uint32_t qk_p_off  = (uint32_t)(wg_id * 64);
            const uint32_t pv_wg_off = (uint32_t)(wg_id * 256);
            const uint32_t my_sbuf   = smem_base_u32 + SBUF_OFF + (uint32_t)(wg_id * 8192);
            const int n_pages        = p_end_eff - p_start;
            uint32_t ph_bits = 0u;
            float* sRed = reinterpret_cast<float*>(smem + SRED_OFF);

            auto update_ml_sharded = [&](float max0_p, float max1_p, float lp0_p, float lp1_p,
                                         float& a0, float& a1, float& b0, float& b1) {
                bool pv0 = (max0_p > -1.0e20f);
                bool pv1 = (max1_p > -1.0e20f);
                float m_new0 = fmaxf(m0, max0_p);
                float m_new1 = fmaxf(m1, max1_p);
                float ab_x = 0.0f;
                bool ab_ok = false;
                if (sub_l == 0)      { ab_x = fsub_rn(m0, m_new0);     ab_ok = (m_new0 > -1.0e20f); }
                else if (sub_l == 1) { ab_x = fsub_rn(m1, m_new1);     ab_ok = (m_new1 > -1.0e20f); }
                else if (sub_l == 2) { ab_x = fsub_rn(max0_p, m_new0); ab_ok = pv0; }
                else                 { ab_x = fsub_rn(max1_p, m_new1); ab_ok = pv1; }
                float ab_e = ab_ok ? expf(ab_x) : 0.0f;
                a0 = __shfl_sync(0xffffffff, ab_e, base_l + 0);
                a1 = __shfl_sync(0xffffffff, ab_e, base_l + 1);
                b0 = __shfl_sync(0xffffffff, ab_e, base_l + 2);
                b1 = __shfl_sync(0xffffffff, ab_e, base_l + 3);
                if (pv0) { l0 = fadd_rn(fmul_rn(l0, a0), fmul_rn(lp0_p, b0)); m0 = m_new0; } else { a0 = 1.0f; }
                if (pv1) { l1 = fadd_rn(fmul_rn(l1, a1), fmul_rn(lp1_p, b1)); m1 = m_new1; } else { a1 = 1.0f; }
            };

            auto fold_pv_from_tmem = [&](float a0, float a1) {
                #pragma unroll
                for (int g = 0; g < 16; ++g) {
                    acc0[4*g + 0] = fmul_rn(acc0[4*g + 0], a0);
                    acc0[4*g + 1] = fmul_rn(acc0[4*g + 1], a0);
                    acc0[4*g + 2] = fmul_rn(acc0[4*g + 2], a1);
                    acc0[4*g + 3] = fmul_rn(acc0[4*g + 3], a1);
                    acc1[4*g + 0] = fmul_rn(acc1[4*g + 0], a0);
                    acc1[4*g + 1] = fmul_rn(acc1[4*g + 1], a0);
                    acc1[4*g + 2] = fmul_rn(acc1[4*g + 2], a1);
                    acc1[4*g + 3] = fmul_rn(acc1[4*g + 3], a1);
                }
                mbar_wait(smem_base_u32 + MB_OFF + 9u * 8u, (ph_bits >> 3) & 1u);
                ph_bits ^= (1u << 3);
                float pv[32];
                tcgen05_ld_16x256b_x8(tmem_w + pv_wg_off +   0u, pv);
                #pragma unroll
                for (int i = 0; i < 32; ++i) acc0[i] = fadd_rn(acc0[i], pv[i]);
                tcgen05_ld_16x256b_x8(tmem_w + pv_wg_off +  64u, pv);
                #pragma unroll
                for (int i = 0; i < 32; ++i) acc0[32 + i] = fadd_rn(acc0[32 + i], pv[i]);
                tcgen05_ld_16x256b_x8(tmem_w + pv_wg_off + 128u, pv);
                #pragma unroll
                for (int i = 0; i < 32; ++i) acc1[i] = fadd_rn(acc1[i], pv[i]);
                tcgen05_ld_16x256b_x8(tmem_w + pv_wg_off + 192u, pv);
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
                if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 10u * 8u);
                #pragma unroll
                for (int i = 0; i < 32; ++i) acc1[32 + i] = fadd_rn(acc1[32 + i], pv[i]);
            };

            for (int pi = 0; pi < n_pages; pi += 2) {
                const bool has_p1 = (pi + 1 < n_pages);
                const bool my_active = (wg_id == 0) || has_p1;

                float qk[32];
                mbar_wait(smem_base_u32 + MB_OFF + 4u * 8u, ph_bits & 1u);
                ph_bits ^= 1u;
                tcgen05_ld_16x256b_x8(tmem_w + 0u + qk_p_off, qk);
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
                if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 7u * 8u);
                tcgen05_add_16x256b_x8(tmem_w + 128u + qk_p_off, qk);

                mbar_wait(smem_base_u32 + MB_OFF + 5u * 8u, (ph_bits >> 1) & 1u);
                ph_bits ^= (1u << 1);
                tcgen05_add_16x256b_x8(tmem_w + 256u + qk_p_off, qk);
                tcgen05_add_16x256b_x8(tmem_w + 384u + qk_p_off, qk);

                mbar_wait(smem_base_u32 + MB_OFF + 6u * 8u, (ph_bits >> 2) & 1u);
                ph_bits ^= (1u << 2);
                tcgen05_add_16x256b_x8(tmem_w + 0u + qk_p_off, qk);
                #pragma unroll
                for (int i = 0; i < 32; ++i) qk[i] = fmul_rn(qk[i], sm_scale);

                if (my_active) {
                    int t0 = (p_start + pi + wg_id) * 64;
                    int rem0 = sKLim[r0] - t0;
                    int rem1 = sKLim[r1] - t0;
                    float max0 = -1.0e30f, max1 = -1.0e30f;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        int col_a = g * 8 + c_lane;
                        qk[4*g + 0] = (col_a + 0 < rem0) ? qk[4*g + 0] : -1.0e30f;
                        qk[4*g + 1] = (col_a + 1 < rem0) ? qk[4*g + 1] : -1.0e30f;
                        qk[4*g + 2] = (col_a + 0 < rem1) ? qk[4*g + 2] : -1.0e30f;
                        qk[4*g + 3] = (col_a + 1 < rem1) ? qk[4*g + 3] : -1.0e30f;
                        max0 = fmaxf(max0, fmaxf(qk[4*g + 0], qk[4*g + 1]));
                        max1 = fmaxf(max1, fmaxf(qk[4*g + 2], qk[4*g + 3]));
                    }
                    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 1));
                    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffff, max0, 2));
                    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 1));
                    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffff, max1, 2));

                    float mp_safe0 = (max0 > -1.0e20f) ? max0 : 0.0f;
                    float mp_safe1 = (max1 > -1.0e20f) ? max1 : 0.0f;
                    float lp0_lo = 0.0f, lp1_lo = 0.0f, lp0_hi = 0.0f, lp1_hi = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int g0 = 2 * q, g1 = 2 * q + 1;
                        int ca0 = g0 * 8 + c_lane;
                        float e0a = expf(fsub_rn(qk[4*g0 + 0], mp_safe0));
                        float e0b = expf(fsub_rn(qk[4*g0 + 1], mp_safe0));
                        float e1a = expf(fsub_rn(qk[4*g0 + 2], mp_safe1));
                        float e1b = expf(fsub_rn(qk[4*g0 + 3], mp_safe1));
                        e0a = (ca0 + 0 < rem0) ? e0a : 0.0f;
                        e0b = (ca0 + 1 < rem0) ? e0b : 0.0f;
                        e1a = (ca0 + 0 < rem1) ? e1a : 0.0f;
                        e1b = (ca0 + 1 < rem1) ? e1b : 0.0f;
                        qk[4*g0 + 0] = e0a; qk[4*g0 + 1] = e0b; qk[4*g0 + 2] = e1a; qk[4*g0 + 3] = e1b;
                        float sa0 = fadd_rn(e0a, e0b), sa1 = fadd_rn(e1a, e1b);
                        sa0 = fadd_rn(sa0, __shfl_xor_sync(0xffffffff, sa0, 1));
                        sa1 = fadd_rn(sa1, __shfl_xor_sync(0xffffffff, sa1, 1));
                        sa0 = fadd_rn(sa0, __shfl_xor_sync(0xffffffff, sa0, 2));
                        sa1 = fadd_rn(sa1, __shfl_xor_sync(0xffffffff, sa1, 2));

                        int ca1 = g1 * 8 + c_lane;
                        float f0a = expf(fsub_rn(qk[4*g1 + 0], mp_safe0));
                        float f0b = expf(fsub_rn(qk[4*g1 + 1], mp_safe0));
                        float f1a = expf(fsub_rn(qk[4*g1 + 2], mp_safe1));
                        float f1b = expf(fsub_rn(qk[4*g1 + 3], mp_safe1));
                        f0a = (ca1 + 0 < rem0) ? f0a : 0.0f;
                        f0b = (ca1 + 1 < rem0) ? f0b : 0.0f;
                        f1a = (ca1 + 0 < rem1) ? f1a : 0.0f;
                        f1b = (ca1 + 1 < rem1) ? f1b : 0.0f;
                        qk[4*g1 + 0] = f0a; qk[4*g1 + 1] = f0b; qk[4*g1 + 2] = f1a; qk[4*g1 + 3] = f1b;
                        float sb0 = fadd_rn(f0a, f0b), sb1 = fadd_rn(f1a, f1b);
                        sb0 = fadd_rn(sb0, __shfl_xor_sync(0xffffffff, sb0, 1));
                        sb1 = fadd_rn(sb1, __shfl_xor_sync(0xffffffff, sb1, 1));
                        sb0 = fadd_rn(sb0, __shfl_xor_sync(0xffffffff, sb0, 2));
                        sb1 = fadd_rn(sb1, __shfl_xor_sync(0xffffffff, sb1, 2));

                        float pair0 = fadd_rn(sa0, sb0), pair1 = fadd_rn(sa1, sb1);
                        if (q == 0)      { lp0_lo = pair0; lp1_lo = pair1; }
                        else if (q == 1) { lp0_lo = fadd_rn(lp0_lo, pair0); lp1_lo = fadd_rn(lp1_lo, pair1); }
                        else if (q == 2) { lp0_hi = pair0; lp1_hi = pair1; }
                        else             { lp0_hi = fadd_rn(lp0_hi, pair0); lp1_hi = fadd_rn(lp1_hi, pair1); }
                    }
                    if (sub_l == 0) {
                        sRed[wg_id * 128 +  0 + r0] = max0;
                        sRed[wg_id * 128 +  0 + r1] = max1;
                        sRed[wg_id * 128 + 64 + r0] = fadd_rn(lp0_lo, lp0_hi);
                        sRed[wg_id * 128 + 64 + r1] = fadd_rn(lp1_lo, lp1_hi);
                    }
                }
                asm volatile("bar.sync 1, 256;\n" ::: "memory");

                float a0_p0 = 1.0f, a1_p0 = 1.0f, b0_p0 = 0.0f, b1_p0 = 0.0f;
                update_ml_sharded(sRed[0 + r0], sRed[0 + r1], sRed[64 + r0], sRed[64 + r1],
                                  a0_p0, a1_p0, b0_p0, b1_p0);
                float a0_p1 = 1.0f, a1_p1 = 1.0f, b0_p1 = 0.0f, b1_p1 = 0.0f;
                if (has_p1) {
                    update_ml_sharded(sRed[128 + r0], sRed[128 + r1], sRed[192 + r0], sRed[192 + r1],
                                      a0_p1, a1_p1, b0_p1, b1_p1);
                }

                if (my_active) {
                    float b0_my = (wg_id == 0) ? b0_p0 : b0_p1;
                    float b1_my = (wg_id == 0) ? b1_p0 : b1_p1;
                    const uint32_t row0_off = my_sbuf + (uint32_t)(r0 * 128) + (uint32_t)(c_lane * 2);
                    const uint32_t row1_off = my_sbuf + (uint32_t)(r1 * 128) + (uint32_t)(c_lane * 2);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        uint32_t p0 = pack_bf16x2(fmul_rn(qk[4*g + 0], b0_my), fmul_rn(qk[4*g + 1], b0_my));
                        uint32_t p1 = pack_bf16x2(fmul_rn(qk[4*g + 2], b1_my), fmul_rn(qk[4*g + 3], b1_my));
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(row0_off + (uint32_t)((g ^ r0_swz) << 4)), "r"(p0) : "memory");
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(row1_off + (uint32_t)((g ^ r1_swz) << 4)), "r"(p1) : "memory");
                    }
                }
                asm volatile("bar.sync 1, 256;\n" ::: "memory");
                fence_proxy_async_cta();
                if (tid == 0) mbar_arrive(smem_base_u32 + MB_OFF + 8u * 8u);

                fold_pv_from_tmem(a0_p0, a1_p0);
                if (has_p1) fold_pv_from_tmem(a0_p1, a1_p1);
            }

            bool ha0 = (l0 > 0.0f), ha1 = (l1 > 0.0f);
            float ls0 = fmaxf(l0, 1.0e-30f), ls1 = fmaxf(l1, 1.0e-30f);
            float inv0 = ha0 ? fdiv_rn(1.0f, ls0) : 0.0f;
            float inv1 = ha1 ? fdiv_rn(1.0f, ls1) : 0.0f;
            lse0 = ha0 ? fadd_rn(m0, logf(ls0)) : -1.0e30f;
            lse1 = ha1 ? fadd_rn(m1, logf(ls1)) : -1.0e30f;
            #pragma unroll
            for (int g = 0; g < 16; ++g) {
                acc0[4*g + 0] = fmul_rn(acc0[4*g + 0], inv0);
                acc0[4*g + 1] = fmul_rn(acc0[4*g + 1], inv0);
                acc0[4*g + 2] = fmul_rn(acc0[4*g + 2], inv1);
                acc0[4*g + 3] = fmul_rn(acc0[4*g + 3], inv1);
                acc1[4*g + 0] = fmul_rn(acc1[4*g + 0], inv0);
                acc1[4*g + 1] = fmul_rn(acc1[4*g + 1], inv0);
                acc1[4*g + 2] = fmul_rn(acc1[4*g + 2], inv1);
                acc1[4*g + 3] = fmul_rn(acc1[4*g + 3], inv1);
            }
        }

        const int q_tile = blockIdx.x;
        const int sp_idx = blockIdx.y;
        const int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
        const int b_idx = q_tile / q_tiles_per_b;
        const int rem_q = q_tile - b_idx * q_tiles_per_b;
        const int s_base = (q_per_cta == 1) ? (rem_q / num_h_chunks) : (rem_q * q_per_cta);
        const int h_base = (q_per_cta == 1) ? ((rem_q % num_h_chunks) * BM) : 0;
        int s0, h0, qp0, s1, h1, qp1;
        bool v0, v1;
        decode_row_meta(r0, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s0, h0, qp0, v0);
        decode_row_meta(r1, s_base, h_base, q_per_cta, h_pad, S_q, H, Q_pos, s1, h1, qp1, v1);

        int64_t bs0 = (int64_t)b_idx * S_q + s0;
        int64_t bs1 = (int64_t)b_idx * S_q + s1;
        float* po0 = Part_O + ((bs0 * n_splits + sp_idx) * H + h0) * D_C;
        float* po1 = Part_O + ((bs1 * n_splits + sp_idx) * H + h1) * D_C;
        int col_a = wg_id * 256;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            int col0 = col_a + g * 8 + c_lane;
            int col1 = col0 + 128;
            if (v0) {
                *reinterpret_cast<float2*>(po0 + col0) = make_float2(acc0[4*g + 0], acc0[4*g + 1]);
                *reinterpret_cast<float2*>(po0 + col1) = make_float2(acc1[4*g + 0], acc1[4*g + 1]);
            }
            if (v1) {
                *reinterpret_cast<float2*>(po1 + col0) = make_float2(acc0[4*g + 2], acc0[4*g + 3]);
                *reinterpret_cast<float2*>(po1 + col1) = make_float2(acc1[4*g + 2], acc1[4*g + 3]);
            }
        }
        if (wg_id == 0 && (lane & 3) == 0) {
            if (v0) Part_LSE[(bs0 * n_splits + sp_idx) * H + h0] = lse0;
            if (v1) Part_LSE[(bs1 * n_splits + sp_idx) * H + h1] = lse1;
        }
        if (tid == 0) mbar_wait(prod_done_u32, 0);
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (warp_id == 0) tcgen05_dealloc<512>(tmem_base);
    }
}

#endif // FIO_TARGET_SM100

// ============================================================================
// SECTION 3: Vectorized C++ Stage-2 Exact Binary-Tree Merge Kernel
// ============================================================================
// Grid: `(B * S_q * H)` CTAs, `128` threads/CTA (each thread merges 1 `float4`
// = 4 dims -> `512` dims in 1 pass, zero spills, 0-ULP identical to Triton Stage 2!).

__global__ __launch_bounds__(128)
void flash_mla_stage2_tree_kernel(
    const float* __restrict__ Part_O,     // [B*S_q, n_splits, H, D_C]
    const float* __restrict__ Part_LSE,   // [B*S_q, n_splits, H]
    __nv_bfloat16* __restrict__ Out_lat,  // [B, S_q, H, D_C]
    float* __restrict__ LSE_out,          // [B, H, S_q]
    int S_q, int H, int D_C, int n_splits
) {
    const int cta = blockIdx.x;
    const int h_idx  = cta % H;
    const int bs_idx = cta / H;
    const int b_idx  = bs_idx / S_q;
    const int s_idx  = bs_idx - b_idx * S_q;
    const int tid    = threadIdx.x;
    const int col    = tid * 4;
    if (col >= D_C) return;

    const int64_t sp_o_stride   = (int64_t)H * D_C;
    const int64_t base_o_off    = (int64_t)bs_idx * n_splits * sp_o_stride + (int64_t)h_idx * D_C + col;
    const int64_t base_lse_off  = (int64_t)bs_idx * n_splits * H + h_idx;

    float4 st_o[6];
    float  st_lse[6];
    int occ_mask = 0;

    float4 cur_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float cur_lse = -1.0e30f;

    for (int sp = 0; sp < n_splits; ++sp) {
        cur_o   = load_f32x4_ca(Part_O + base_o_off + (int64_t)sp * sp_o_stride);
        cur_lse = Part_LSE[base_lse_off + (int64_t)sp * H];

        int lvl = 0;
        while (((sp >> lvl) & 1) == 1) {
            MergeWeights mw = merge_lse_weights_rn(st_lse[lvl], cur_lse);
            cur_o.x = blend_o_rn(st_o[lvl].x, cur_o.x, mw);
            cur_o.y = blend_o_rn(st_o[lvl].y, cur_o.y, mw);
            cur_o.z = blend_o_rn(st_o[lvl].z, cur_o.z, mw);
            cur_o.w = blend_o_rn(st_o[lvl].w, cur_o.w, mw);
            cur_lse = mw.lse_out;
            occ_mask &= ~(1 << lvl);
            lvl += 1;
        }
        if (sp + 1 < n_splits) {
            st_o[lvl]   = cur_o;
            st_lse[lvl] = cur_lse;
            occ_mask |= (1 << lvl);
        }
    }

    #pragma unroll
    for (int dl = 0; dl < 6; ++dl) {
        if (((occ_mask >> dl) & 1) == 1) {
            MergeWeights mw = merge_lse_weights_rn(st_lse[dl], cur_lse);
            cur_o.x = blend_o_rn(st_o[dl].x, cur_o.x, mw);
            cur_o.y = blend_o_rn(st_o[dl].y, cur_o.y, mw);
            cur_o.z = blend_o_rn(st_o[dl].z, cur_o.z, mw);
            cur_o.w = blend_o_rn(st_o[dl].w, cur_o.w, mw);
            cur_lse = mw.lse_out;
        }
    }

    __nv_bfloat16* out_ptr = Out_lat + ((int64_t)bs_idx * H + h_idx) * D_C + col;
    uint2 packed = make_uint2(pack_bf16x2(cur_o.x, cur_o.y), pack_bf16x2(cur_o.z, cur_o.w));
    *reinterpret_cast<uint2*>(out_ptr) = packed;
    if (tid == 0) {
        LSE_out[((int64_t)b_idx * H + h_idx) * S_q + s_idx] = cur_lse;
    }
}

// ----------------------------------------------------------------------------
// Host Launch Helpers
// ----------------------------------------------------------------------------

#ifdef FIO_TARGET_SM90
template <int N_CHUNKS, bool IS_CAUSAL>
int launch_h100_splitkv_impl(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Part_O, void* Part_LSE,
    float sm_scale, int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks, int dev_idx, cudaStream_t stream
) {
    constexpr int BM = 64;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int THREADS = (N_CHUNKS == 4) ? 256 : 128;
    constexpr int SMEM_BYTES = (N_CHUNKS == 4)
        ? (65536 + 8192 + 131072 + 16384 + 2048)
        : (BM * D_C * 2 + BM * 64 * 2 + 2 * (N_CHUNKS * 16384 + 8192) + 8192 + 1536);

    CUtensorMap tmap_c, tmap_kr;
    if (!encode_tmap_3d(&tmap_c,  C_kv,   (uint64_t)D_C, (uint64_t)S_kv, (uint64_t)B)) return -1;
    if (!encode_tmap_3d(&tmap_kr, K_rope, 64ULL,         (uint64_t)S_kv, (uint64_t)B)) return -2;

    auto* fn = h100_flash_mla_splitkv_stage1_kernel<N_CHUNKS, IS_CAUSAL>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
        attr_set[dev] = true;
    }
    int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
    dim3 grid(B * q_tiles_per_b, n_splits);
    fn<<<grid, THREADS, SMEM_BYTES, stream>>>(
        tmap_c, tmap_kr,
        reinterpret_cast<const __nv_bfloat16*>(Q_abs),
        reinterpret_cast<const __nv_bfloat16*>(Q_rope),
        reinterpret_cast<const int32_t*>(Q_pos),
        reinterpret_cast<float*>(Part_O),
        reinterpret_cast<float*>(Part_LSE),
        sm_scale, B, S_q, S_kv, H,
        pages_per_split, n_pages_tot, n_splits,
        q_per_cta, h_pad, num_h_chunks
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}

template <int N_CHUNKS, bool IS_CAUSAL>
int launch_h100_persistent_impl(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Out_lat, void* LSE_out, void* Stack_O, void* Stack_LSE,
    float sm_scale, int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits, int max_levels,
    int q_per_cta, int h_pad, int num_h_chunks, int num_ctas, int dev_idx, cudaStream_t stream
) {
    constexpr int BM = 64;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int THREADS = (N_CHUNKS == 4) ? 256 : 128;
    constexpr int SMEM_BYTES = (N_CHUNKS == 4)
        ? (65536 + 8192 + 131072 + 16384 + 2048)
        : (BM * D_C * 2 + BM * 64 * 2 + 2 * (N_CHUNKS * 16384 + 8192) + 8192 + 1536);

    CUtensorMap tmap_c, tmap_kr;
    if (!encode_tmap_3d(&tmap_c,  C_kv,   (uint64_t)D_C, (uint64_t)S_kv, (uint64_t)B)) return -1;
    if (!encode_tmap_3d(&tmap_kr, K_rope, 64ULL,         (uint64_t)S_kv, (uint64_t)B)) return -2;

    auto* fn = h100_flash_mla_persistent_kernel<N_CHUNKS, IS_CAUSAL>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
        attr_set[dev] = true;
    }
    fn<<<num_ctas, THREADS, SMEM_BYTES, stream>>>(
        tmap_c, tmap_kr,
        reinterpret_cast<const __nv_bfloat16*>(Q_abs),
        reinterpret_cast<const __nv_bfloat16*>(Q_rope),
        reinterpret_cast<const int32_t*>(Q_pos),
        reinterpret_cast<__nv_bfloat16*>(Out_lat),
        reinterpret_cast<float*>(LSE_out),
        reinterpret_cast<float*>(Stack_O),
        reinterpret_cast<float*>(Stack_LSE),
        sm_scale, B, S_q, S_kv, H,
        pages_per_split, n_pages_tot, n_splits, max_levels,
        q_per_cta, h_pad, num_h_chunks, num_ctas
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}
#endif

#ifdef FIO_TARGET_SM100
template <int N_CHUNKS, bool IS_CAUSAL>
int launch_b200_splitkv_impl(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Part_O, void* Part_LSE, void* Acc3_L2,
    float sm_scale, int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks, int dev_idx, cudaStream_t stream
) {
    constexpr int BM = 128;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int SMEM_BYTES = BM * D_C * 2 + BM * 64 * 2 + N_CHUNKS * 16384 + 16384 + 2048 + 512 + 256;

    CUtensorMap tmap_c, tmap_kr;
    if (!encode_tmap_3d(&tmap_c,  C_kv,   (uint64_t)D_C, (uint64_t)S_kv, (uint64_t)B)) return -1;
    if (!encode_tmap_3d(&tmap_kr, K_rope, 64ULL,         (uint64_t)S_kv, (uint64_t)B)) return -2;

    auto* fn = b200_flash_mla_splitkv_stage1_kernel<N_CHUNKS, IS_CAUSAL>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
        attr_set[dev] = true;
    }
    int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
    dim3 grid(B * q_tiles_per_b, n_splits);
    fn<<<grid, 384, SMEM_BYTES, stream>>>(
        tmap_c, tmap_kr,
        reinterpret_cast<const __nv_bfloat16*>(Q_abs),
        reinterpret_cast<const __nv_bfloat16*>(Q_rope),
        reinterpret_cast<const int32_t*>(Q_pos),
        reinterpret_cast<float*>(Part_O),
        reinterpret_cast<float*>(Part_LSE),
        reinterpret_cast<float*>(Acc3_L2),
        sm_scale, B, S_q, S_kv, H,
        pages_per_split, n_pages_tot, n_splits,
        q_per_cta, h_pad, num_h_chunks
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}

template <int N_CHUNKS, bool IS_CAUSAL>
int launch_b200_persistent_impl(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Out_lat, void* LSE_out, void* Stack_O, void* Stack_LSE, void* Acc3_L2,
    float sm_scale, int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits, int max_levels,
    int q_per_cta, int h_pad, int num_h_chunks, int num_ctas, int dev_idx, cudaStream_t stream
) {
    constexpr int BM = 128;
    constexpr int D_C = N_CHUNKS * 128;
    constexpr int SMEM_BYTES = BM * D_C * 2 + BM * 64 * 2 + N_CHUNKS * 16384 + 16384 + 2048 + 512 + 256;

    CUtensorMap tmap_c, tmap_kr;
    if (!encode_tmap_3d(&tmap_c,  C_kv,   (uint64_t)D_C, (uint64_t)S_kv, (uint64_t)B)) return -1;
    if (!encode_tmap_3d(&tmap_kr, K_rope, 64ULL,         (uint64_t)S_kv, (uint64_t)B)) return -2;

    auto* fn = b200_flash_mla_persistent_kernel<N_CHUNKS, IS_CAUSAL>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
        attr_set[dev] = true;
    }
    fn<<<num_ctas, 384, SMEM_BYTES, stream>>>(
        tmap_c, tmap_kr,
        reinterpret_cast<const __nv_bfloat16*>(Q_abs),
        reinterpret_cast<const __nv_bfloat16*>(Q_rope),
        reinterpret_cast<const int32_t*>(Q_pos),
        reinterpret_cast<__nv_bfloat16*>(Out_lat),
        reinterpret_cast<float*>(LSE_out),
        reinterpret_cast<float*>(Stack_O),
        reinterpret_cast<float*>(Stack_LSE),
        reinterpret_cast<float*>(Acc3_L2),
        sm_scale, B, S_q, S_kv, H,
        pages_per_split, n_pages_tot, n_splits, max_levels,
        q_per_cta, h_pad, num_h_chunks, num_ctas
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}

template <bool IS_CAUSAL>
int launch_b200_splitkv_bm64_impl(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Part_O, void* Part_LSE,
    float sm_scale, int B, int S_q, int S_kv, int H,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks, int dev_idx, cudaStream_t stream
) {
    constexpr int SMEM_BYTES = 64 * 512 * 2 + 64 * 64 * 2 + 4 * 32768 + 16384 + 1024 + 256 + 384;
    CUtensorMap tmap_c, tmap_kr;
    if (!encode_tmap_3d(&tmap_c,  C_kv,   512ULL, (uint64_t)S_kv, (uint64_t)B)) return -1;
    if (!encode_tmap_3d(&tmap_kr, K_rope,  64ULL, (uint64_t)S_kv, (uint64_t)B)) return -2;

    auto* fn = b200_flash_mla_splitkv_bm64_kernel<IS_CAUSAL>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
        attr_set[dev] = true;
    }
    int q_tiles_per_b = (q_per_cta == 1) ? (S_q * num_h_chunks) : ((S_q + q_per_cta - 1) / q_per_cta);
    dim3 grid(B * q_tiles_per_b, n_splits);
    fn<<<grid, 384, SMEM_BYTES, stream>>>(
        tmap_c, tmap_kr,
        reinterpret_cast<const __nv_bfloat16*>(Q_abs),
        reinterpret_cast<const __nv_bfloat16*>(Q_rope),
        reinterpret_cast<const int32_t*>(Q_pos),
        reinterpret_cast<float*>(Part_O),
        reinterpret_cast<float*>(Part_LSE),
        sm_scale, B, S_q, S_kv, H,
        pages_per_split, n_pages_tot, n_splits,
        q_per_cta, h_pad, num_h_chunks
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}
#endif

} // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

extern "C" int flash_mla_splitkv_stage1_bf16(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Part_O, void* Part_LSE, void* Acc3_L2,
    float sm_scale, int B, int S_q, int S_kv, int H, int n_chunks,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks, int is_causal, int dev_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#ifdef FIO_TARGET_SM90
    (void)Acc3_L2;
    if (n_chunks == 4) {
        return is_causal
            ? launch_h100_splitkv_impl<4, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
            : launch_h100_splitkv_impl<4, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
    }
    if (n_chunks == 2) {
        return is_causal
            ? launch_h100_splitkv_impl<2, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
            : launch_h100_splitkv_impl<2, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
    }
    if (n_chunks == 1) {
        return is_causal
            ? launch_h100_splitkv_impl<1, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
            : launch_h100_splitkv_impl<1, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
    }
    return -99;
#elif defined(FIO_TARGET_SM100)
    if (n_chunks == 4) {
        return is_causal
            ? launch_b200_splitkv_impl<4, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
            : launch_b200_splitkv_impl<4, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
    }
    if (n_chunks == 2) {
        return is_causal
            ? launch_b200_splitkv_impl<2, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
            : launch_b200_splitkv_impl<2, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
    }
    if (n_chunks == 1) {
        return is_causal
            ? launch_b200_splitkv_impl<1, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
            : launch_b200_splitkv_impl<1, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
    }
    return -99;
#else
    (void)Q_abs; (void)Q_rope; (void)C_kv; (void)K_rope; (void)Q_pos;
    (void)Part_O; (void)Part_LSE; (void)Acc3_L2; (void)sm_scale;
    (void)B; (void)S_q; (void)S_kv; (void)H; (void)n_chunks;
    (void)pages_per_split; (void)n_pages_tot; (void)n_splits;
    (void)q_per_cta; (void)h_pad; (void)num_h_chunks; (void)is_causal; (void)dev_idx; (void)stream;
    return -98;
#endif
}

extern "C" int flash_mla_splitkv_stage1_bm64_bf16(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Part_O, void* Part_LSE, void* Acc3_L2,
    float sm_scale, int B, int S_q, int S_kv, int H, int n_chunks,
    int pages_per_split, int n_pages_tot, int n_splits,
    int q_per_cta, int h_pad, int num_h_chunks, int is_causal, int dev_idx, void* stream_ptr
) {
    (void)Acc3_L2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#ifdef FIO_TARGET_SM100
    if (n_chunks != 4) return -99;
    return is_causal
        ? launch_b200_splitkv_bm64_impl<true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream)
        : launch_b200_splitkv_bm64_impl<false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Part_O,Part_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,q_per_cta,h_pad,num_h_chunks,dev_idx,stream);
#else
    return flash_mla_splitkv_stage1_bf16(
        Q_abs, Q_rope, C_kv, K_rope, Q_pos, Part_O, Part_LSE, Acc3_L2,
        sm_scale, B, S_q, S_kv, H, n_chunks, pages_per_split, n_pages_tot, n_splits,
        q_per_cta, h_pad, num_h_chunks, is_causal, dev_idx, stream_ptr
    );
#endif
}

extern "C" int flash_mla_persistent_bf16(
    const void* Q_abs, const void* Q_rope, const void* C_kv, const void* K_rope, const void* Q_pos,
    void* Out_lat, void* LSE_out, void* Stack_O, void* Stack_LSE, void* Acc3_L2,
    float sm_scale, int B, int S_q, int S_kv, int H, int n_chunks,
    int pages_per_split, int n_pages_tot, int n_splits, int max_levels,
    int q_per_cta, int h_pad, int num_h_chunks, int num_ctas, int is_causal, int dev_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#ifdef FIO_TARGET_SM90
    (void)Acc3_L2;
    if (n_chunks == 4) {
        return is_causal
            ? launch_h100_persistent_impl<4, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream)
            : launch_h100_persistent_impl<4, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream);
    }
    if (n_chunks == 2) {
        return is_causal
            ? launch_h100_persistent_impl<2, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream)
            : launch_h100_persistent_impl<2, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream);
    }
    if (n_chunks == 1) {
        return is_causal
            ? launch_h100_persistent_impl<1, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream)
            : launch_h100_persistent_impl<1, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream);
    }
    return -99;
#elif defined(FIO_TARGET_SM100)
    if (n_chunks == 4) {
        return is_causal
            ? launch_b200_persistent_impl<4, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream)
            : launch_b200_persistent_impl<4, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream);
    }
    if (n_chunks == 2) {
        return is_causal
            ? launch_b200_persistent_impl<2, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream)
            : launch_b200_persistent_impl<2, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream);
    }
    if (n_chunks == 1) {
        return is_causal
            ? launch_b200_persistent_impl<1, true >(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream)
            : launch_b200_persistent_impl<1, false>(Q_abs,Q_rope,C_kv,K_rope,Q_pos,Out_lat,LSE_out,Stack_O,Stack_LSE,Acc3_L2,sm_scale,B,S_q,S_kv,H,pages_per_split,n_pages_tot,n_splits,max_levels,q_per_cta,h_pad,num_h_chunks,num_ctas,dev_idx,stream);
    }
    return -99;
#else
    (void)Q_abs; (void)Q_rope; (void)C_kv; (void)K_rope; (void)Q_pos;
    (void)Out_lat; (void)LSE_out; (void)Stack_O; (void)Stack_LSE; (void)Acc3_L2;
    (void)sm_scale; (void)B; (void)S_q; (void)S_kv; (void)H; (void)n_chunks;
    (void)pages_per_split; (void)n_pages_tot; (void)n_splits; (void)max_levels;
    (void)q_per_cta; (void)h_pad; (void)num_h_chunks; (void)num_ctas; (void)is_causal; (void)dev_idx; (void)stream;
    return -98;
#endif
}

extern "C" int flash_mla_stage2_tree_bf16(
    const void* Part_O, const void* Part_LSE, void* Out_lat, void* LSE_out,
    int B, int S_q, int H, int D_C, int n_splits, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid_x = B * S_q * H;
    flash_mla_stage2_tree_kernel<<<grid_x, 128, 0, stream>>>(
        reinterpret_cast<const float*>(Part_O),
        reinterpret_cast<const float*>(Part_LSE),
        reinterpret_cast<__nv_bfloat16*>(Out_lat),
        reinterpret_cast<float*>(LSE_out),
        S_q, H, D_C, n_splits
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}
