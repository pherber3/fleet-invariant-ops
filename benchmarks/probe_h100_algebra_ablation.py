"""Standalone Modal H100 ablation benchmark joining Theorem 1 (Borel coset
filtering) and Algorithm 1 (coordinate-compatible shuffle repair) to end-to-end
GPU latency and bitwise parity across batch sizes.

Evaluates 12 4-warp [BLOCK_M, 64] CTA reduction layouts from
`make_triton_mma_reduce_schedule` (`mmav2_m16n8`, `wgmma_m64n64`, `blocked_1x4`
across BLOCK_M in {16, 64, 128} and 128-bit-aligned 3-bit XOR SMEM swizzle) on
`[4096, M, 64] -> [4096, M]` paged row reductions across M in {16, 64, 128}
against the M = 128 frozen reference (`mmav2_BM128_swiz0`).

Compares four autotuner regimes:
  1. Frozen reference (1 / 12 tiles: `mmav2_BM128_swiz0`)
  2. Unrestricted autotuning (12 / 12 raw tiles, un-repaired)
  3. Algebraic coset filtering (4 / 12 tiles retained by Theorem 1 at 0 shuffles)
  4. Filtering + Algorithm 1 shuffle repair (12 / 12 tiles retained)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "fio-probe-h100-algebra-ablation"
app = modal.App(APP_NAME)
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_h100_algebra_ablation.json"

sys.path.insert(0, str(REPO_ROOT / "src"))

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install(
        "torch==2.11.0",
        "numpy",
        "ninja",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
)


def make_candidate_schedule(bm: int, ver: str, swiz_enable: bool) -> Any:
    from fleet_invariant_ops.verify.f2_flag_algebra import (
        LinearLayout,
        TypedReductionSchedule,
        make_triton_mma_reduce_schedule,
    )

    base = make_triton_mma_reduce_schedule(bm, 64, 4, ver, smem_swizzle_bits=0)
    if not swiz_enable:
        return base
    # 16-byte float4-aligned 3-bit row XOR swizzle: n_logical = n_phys ^ ((m & 7) << 2)
    lay = base.layout
    new_l_red = list(lay.L_red_cols)
    for idx, m_col in enumerate(lay.L_out_cols):
        new_l_red[idx] ^= (m_col & 7) << 2
    swiz_lay = LinearLayout(
        hw_dims=lay.hw_dims,
        d_out=lay.d_out,
        d_red=lay.d_red,
        L_out_cols=lay.L_out_cols,
        L_red_cols=tuple(new_l_red),
        affine_red_offset=lay.affine_red_offset,
    )
    return TypedReductionSchedule(
        layout=swiz_lay,
        stages=base.raw_stages,
        name=f"{ver}_BM{bm}_swiz3x4",
    )


def build_cuda_source_and_metadata() -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    import numpy as np

    from fleet_invariant_ops.verify.f2_flag_algebra import (
        check_schedule_equivalence,
        f2_matvec,
        synthesize_canonical_shuffle,
    )

    ref_sched = make_candidate_schedule(128, "mmav2_m16n8", False)
    cand_specs = [
        ("mmav2_BM128_swiz0", 128, "mmav2_m16n8", False),
        ("mmav2_BM128_swiz3", 128, "mmav2_m16n8", True),
        ("mmav2_BM64_swiz0", 64, "mmav2_m16n8", False),
        ("mmav2_BM64_swiz3", 64, "mmav2_m16n8", True),
        ("mmav2_BM16_swiz0", 16, "mmav2_m16n8", False),
        ("mmav2_BM16_swiz3", 16, "mmav2_m16n8", True),
        ("wgmma_BM128_swiz0", 128, "wgmma_m64n64", False),
        ("wgmma_BM64_swiz3", 64, "wgmma_m64n64", True),
        ("blk_BM128_swiz0", 128, "blocked_1x4", False),
        ("blk_BM64_swiz0", 64, "blocked_1x4", False),
        ("blk_BM16_swiz0", 16, "blocked_1x4", False),
        ("blk_BM16_swiz3", 16, "blocked_1x4", True),
    ]

    schedules = [make_candidate_schedule(bm, ver, sw) for _, bm, ver, sw in cand_specs]
    for _ in range(200):
        for sc in schedules:
            check_schedule_equivalence(ref_sched, sc)
            synthesize_canonical_shuffle(sc, ref_sched)

    chk_times, rep_all_times, rep_out_times = [], [], []
    for sc in schedules:
        eq = check_schedule_equivalence(ref_sched, sc)
        t_c, t_r = [], []
        for _ in range(1000):
            t0 = time.perf_counter_ns()
            check_schedule_equivalence(ref_sched, sc)
            t_c.append((time.perf_counter_ns() - t0) / 1000.0)
            t0 = time.perf_counter_ns()
            synthesize_canonical_shuffle(sc, ref_sched)
            t_r.append((time.perf_counter_ns() - t0) / 1000.0)
        chk_times.extend(t_c)
        rep_all_times.extend(t_r)
        if not eq:
            rep_out_times.extend(t_r)

    host_timings = {
        "coset_check_median_us": round(float(np.median(chk_times)), 2),
        "coset_check_p99_us": round(float(np.percentile(chk_times, 99)), 2),
        "repair_synthesis_all_median_us": round(float(np.median(rep_all_times)), 2),
        "repair_synthesis_out_of_coset_median_us": round(float(np.median(rep_out_times)), 2),
        "repair_synthesis_out_of_coset_p99_us": round(float(np.percentile(rep_out_times, 99)), 2),
    }

    cuda_lines = [
        "#include <torch/extension.h>",
        "#include <cuda_runtime.h>",
        "#include <cstdint>",
        "",
        "__device__ __forceinline__ float fadd_rn_ptx(float a, float b) {",
        "    float res;",
        '    asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(res) : "f"(a), "f"(b));',
        "    return res;",
        "}",
        "",
    ]

    meta_list: list[dict[str, Any]] = []

    def emit_tid_xor_expr(var_name: str, cols_7: list[int], offset: int = 0) -> str:
        terms = [str(offset)] if offset else []
        for bit_i, col_val in enumerate(cols_7):
            if col_val != 0:
                terms.append(f"((({var_name} >> {bit_i}) & 1) ? {col_val} : 0)")
        return " ^ ".join(terms) if terms else "0"

    def emit_kernel(fn_name: str, sched: Any, swiz_enable: bool, plan: Any | None) -> None:
        lay = sched.layout
        d_reg = lay.hw_dims["Reg"]
        bm = 1 << lay.d_out
        reg_lo, reg_hi = lay.level_offsets["Reg"]
        thr_lo, thr_hi = lay.level_offsets["Thr"]
        wrp_lo, wrp_hi = lay.level_offsets["Wrp"]

        reg_red_bits, thr_red_bits, wrp_red_bits = [], [], []
        for st in sched.raw_stages:
            for b in st.hw_basis:
                bi = b.bit_length() - 1
                if reg_lo <= bi < reg_hi:
                    reg_red_bits.append(bi - reg_lo)
                elif thr_lo <= bi < thr_hi:
                    thr_red_bits.append(bi - thr_lo)
                elif wrp_lo <= bi < wrp_hi:
                    wrp_red_bits.append(bi - wrp_lo)

        reg_out_bits = [b for b in range(d_reg) if b not in reg_red_bits]
        n_ro = 1 << len(reg_out_bits)
        n_rr = 1 << len(reg_red_bits)

        # Unswizzled physical SMEM column map: pcol = nc ^ (((mc & 7) << 2) if swiz_enable else 0)
        pcol_cols = list(lay.L_red_cols)
        if swiz_enable:
            for idx_b, m_col in enumerate(lay.L_out_cols):
                pcol_cols[idx_b] ^= (m_col & 7) << 2

        tid_out_cols = list(lay.L_out_cols[d_reg : d_reg + 7])
        tid_pcol_cols = pcol_cols[d_reg : d_reg + 7]

        cuda_lines.append(
            f"__global__ void __launch_bounds__(128) {fn_name}(const float* __restrict__ X, float* __restrict__ Y, int M) {{"
        )
        cuda_lines.append("    const int b_blk = blockIdx.x;")
        cuda_lines.append(f"    const int m_base = blockIdx.y * {bm};")
        cuda_lines.append("    const int tid = threadIdx.x;")
        cuda_lines.append("    const int lane = tid & 31;")
        cuda_lines.append("    const int warp = tid >> 5;")
        cuda_lines.append(f"    __shared__ alignas(16) float smem[{bm}][64];")
        cuda_lines.append("    __shared__ float smem_exch[4][32];")
        cuda_lines.append("")
        n_vec4 = (bm * 64) // 4
        loads_per_tid = n_vec4 // 128
        cuda_lines.append("    const float4* X4 = reinterpret_cast<const float4*>(X + (size_t)b_blk * M * 64);")
        cuda_lines.append("    #pragma unroll")
        cuda_lines.append(f"    for (int i = 0; i < {loads_per_tid}; ++i) {{")
        cuda_lines.append("        int idx4 = tid + i * 128;")
        cuda_lines.append("        int r = idx4 >> 4;")
        cuda_lines.append("        int c4 = idx4 & 15;")
        cuda_lines.append("        int gm = m_base + r;")
        cuda_lines.append("        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);")
        cuda_lines.append("        if (gm < M) { v = X4[(size_t)gm * 16 + c4]; }")
        if swiz_enable:
            cuda_lines.append("        int p_c0 = (c4 * 4) ^ ((r & 7) << 2);")
        else:
            cuda_lines.append("        int p_c0 = c4 * 4;")
        cuda_lines.append("        *reinterpret_cast<float4*>(&smem[r][p_c0]) = v;")
        cuda_lines.append("    }")
        cuda_lines.append("    __syncthreads();")
        cuda_lines.append("")
        cuda_lines.append(f"    const int m_tid = {emit_tid_xor_expr('tid', tid_out_cols)};")
        cuda_lines.append(
            f"    const int p_tid = {emit_tid_xor_expr('tid', tid_pcol_cols, lay.affine_red_offset)};"
        )
        cuda_lines.append(f"    float regs[{n_ro}][{n_rr}];")

        for ro in range(n_ro):
            r_base = 0
            for ib, rb in enumerate(reg_out_bits):
                if (ro >> ib) & 1:
                    r_base |= 1 << rb
            m_ro_const = f2_matvec(lay.L_out_cols[:d_reg], r_base)
            for rr in range(n_rr):
                r_val = r_base
                for ib, rb in enumerate(reg_red_bits):
                    if (rr >> ib) & 1:
                        r_val |= 1 << rb
                p_rr_const = f2_matvec(pcol_cols[:d_reg], r_val)
                cuda_lines.append(
                    f"    regs[{ro}][{rr}] = smem[m_tid ^ {m_ro_const}][p_tid ^ {p_rr_const}];"
                )

        if plan is not None and not plan.already_equivalent:
            pre_perm = list(plan.pre_reg_perm_indices) if plan.pre_reg_perm_indices else list(range(n_rr))
            if pre_perm != list(range(n_rr)):
                cuda_lines.append(f"    {{ float tmp[{n_ro}][{n_rr}];")
                for ro in range(n_ro):
                    cuda_lines.extend(
                        f"      tmp[{ro}][{idx_new}] = regs[{ro}][{idx_old}];"
                        for idx_new, idx_old in enumerate(pre_perm)
                    )
                    cuda_lines.extend(
                        f"      regs[{ro}][{idx_new}] = tmp[{ro}][{idx_new}];"
                        for idx_new in range(n_rr)
                    )
                cuda_lines.append("    }")

            for step in plan.exchange_steps:
                if step.reg_red_bit >= 0:
                    rb = step.reg_red_bit
                    bit_val = 1 << rb
                    if step.mechanism == "xor_shuffle":
                        mask = step.thr_xor_mask or step.lane_xor_mask
                        if step.is_shear:
                            for ro in range(n_ro):
                                for rr_lo in range(n_rr):
                                    if ((rr_lo >> rb) & 1) == 0:
                                        rr_hi = rr_lo | bit_val
                                        cuda_lines.append(
                                            f"    regs[{ro}][{rr_hi}] = __shfl_xor_sync(0xffffffffu, regs[{ro}][{rr_hi}], {mask});"
                                        )
                        else:
                            pred_mask = 1 << step.peer_hw_bit
                            cuda_lines.append(f"    {{ int t_bit = (lane & {pred_mask}) ? 1 : 0;")
                            for ro in range(n_ro):
                                for rr_lo in range(n_rr):
                                    if ((rr_lo >> rb) & 1) == 0:
                                        rr_hi = rr_lo | bit_val
                                        cuda_lines.append(
                                            f"      {{ float sv = t_bit ? regs[{ro}][{rr_lo}] : regs[{ro}][{rr_hi}];"
                                        )
                                        cuda_lines.append(
                                            f"        float rv = __shfl_xor_sync(0xffffffffu, sv, {mask});"
                                        )
                                        cuda_lines.append(
                                            f"        if (t_bit) regs[{ro}][{rr_lo}] = rv; else regs[{ro}][{rr_hi}] = rv; }}"
                                        )
                            cuda_lines.append("    }")
                    elif step.mechanism == "smem_warp_exchange":
                        wmask = step.warp_xor_mask or step.lane_xor_mask
                        tmask = step.thr_xor_mask
                        lane_expr = f"lane ^ {tmask}" if tmask else "lane"
                        if step.is_shear:
                            for ro in range(n_ro):
                                for rr_lo in range(n_rr):
                                    if ((rr_lo >> rb) & 1) == 0:
                                        rr_hi = rr_lo | bit_val
                                        cuda_lines.append(f"    smem_exch[warp][lane] = regs[{ro}][{rr_hi}];")
                                        cuda_lines.append("    __syncthreads();")
                                        cuda_lines.append(
                                            f"    regs[{ro}][{rr_hi}] = smem_exch[warp ^ {wmask}][{lane_expr}];"
                                        )
                                        cuda_lines.append("    __syncthreads();")
                        else:
                            pred_wmask = 1 << step.peer_hw_bit
                            cuda_lines.append(f"    {{ int w_bit = (warp & {pred_wmask}) ? 1 : 0;")
                            for ro in range(n_ro):
                                for rr_lo in range(n_rr):
                                    if ((rr_lo >> rb) & 1) == 0:
                                        rr_hi = rr_lo | bit_val
                                        cuda_lines.append(
                                            f"      {{ smem_exch[warp][lane] = w_bit ? regs[{ro}][{rr_lo}] : regs[{ro}][{rr_hi}];"
                                        )
                                        cuda_lines.append("        __syncthreads();")
                                        cuda_lines.append(f"        float rv = smem_exch[warp ^ {wmask}][{lane_expr}];")
                                        cuda_lines.append("        __syncthreads();")
                                        cuda_lines.append(
                                            f"        if (w_bit) regs[{ro}][{rr_lo}] = rv; else regs[{ro}][{rr_hi}] = rv; }}"
                                        )
                            cuda_lines.append("    }")

            perm = list(plan.reg_perm_indices)
            if perm != list(range(n_rr)):
                cuda_lines.append(f"    {{ float tmp[{n_ro}][{n_rr}];")
                for ro in range(n_ro):
                    cuda_lines.extend(
                        f"      tmp[{ro}][{idx_new}] = regs[{ro}][{idx_old}];"
                        for idx_new, idx_old in enumerate(perm)
                    )
                    cuda_lines.extend(
                        f"      regs[{ro}][{idx_new}] = tmp[{ro}][{idx_new}];"
                        for idx_new in range(n_rr)
                    )
                cuda_lines.append("    }")

        cuda_lines.append(f"    float val[{n_ro}];")
        cuda_lines.append("    #pragma unroll")
        cuda_lines.append(f"    for (int ro = 0; ro < {n_ro}; ++ro) {{")
        span = n_rr
        if span == 1:
            cuda_lines.append("        val[ro] = regs[ro][0];")
        else:
            step_w = span // 2
            cuda_lines.extend(
                f"        float s_{step_w}_{j} = fadd_rn_ptx(regs[ro][{2*j}], regs[ro][{2*j+1}]);"
                for j in range(step_w)
            )
            prev_w = step_w
            while prev_w > 1:
                nw = prev_w // 2
                cuda_lines.extend(
                    f"        float s_{nw}_{j} = fadd_rn_ptx(s_{prev_w}_{2*j}, s_{prev_w}_{2*j+1});"
                    for j in range(nw)
                )
                prev_w = nw
            cuda_lines.append("        val[ro] = s_1_0;")
        cuda_lines.append("    }")

        if plan is not None and not plan.already_equivalent:
            for step in plan.exchange_steps:
                if step.reg_red_bit < 0:
                    tmask = step.lane_xor_mask
                    wmask = 1 << step.peer_hw_bit
                    for ro in range(n_ro):
                        cuda_lines.append(f"    smem_exch[warp][lane] = val[{ro}]; __syncthreads();")
                        cuda_lines.append(
                            f"    if (((warp & {wmask}) != 0) != ((lane & {tmask}) != 0)) val[{ro}] = smem_exch[warp ^ {wmask}][lane ^ {tmask}];"
                        )
                        cuda_lines.append("    __syncthreads();")

        thr_masks = (
            plan.post_reg_thr_xor_masks if plan is not None else tuple(1 << b for b in thr_red_bits)
        )
        for mask in thr_masks:
            cuda_lines.extend(
                f"    {{ float peer = __shfl_xor_sync(0xffffffffu, val[{ro}], {mask}); val[{ro}] = fadd_rn_ptx(val[{ro}], peer); }}"
                for ro in range(n_ro)
            )

        wrp_masks = (
            plan.post_thr_wrp_xor_masks if plan is not None else tuple(1 << b for b in wrp_red_bits)
        )
        for wmask in wrp_masks:
            for ro in range(n_ro):
                cuda_lines.append(f"    smem_exch[warp][lane] = val[{ro}]; __syncthreads();")
                cuda_lines.append(
                    f"    val[{ro}] = fadd_rn_ptx(val[{ro}], smem_exch[warp ^ {wmask}][lane]); __syncthreads();"
                )

        thr_red_mask = sum(1 << b for b in thr_red_bits)
        wrp_red_mask = sum(1 << b for b in wrp_red_bits)
        cuda_lines.append(f"    if (((lane & {thr_red_mask}) == 0) && ((warp & {wrp_red_mask}) == 0)) {{")
        for ro in range(n_ro):
            r_base = 0
            for ib, rb in enumerate(reg_out_bits):
                if (ro >> ib) & 1:
                    r_base |= 1 << rb
            m_ro_const = f2_matvec(lay.L_out_cols[:d_reg], r_base)
            cuda_lines.append(f"        {{ int gm = m_base + (m_tid ^ {m_ro_const});")
            cuda_lines.append(f"          if (gm < M) Y[(size_t)b_blk * M + gm] = val[{ro}]; }}")
        cuda_lines.append("    }")
        cuda_lines.append("}")
        cuda_lines.append("")

    launcher_cases = []
    for idx_c, (name, bm, ver, sw) in enumerate(cand_specs):
        sc = make_candidate_schedule(bm, ver, sw)
        eq = check_schedule_equivalence(ref_sched, sc)
        plan = synthesize_canonical_shuffle(sc, ref_sched)

        fn_raw = f"kern_raw_{idx_c}"
        fn_rep = f"kern_rep_{idx_c}"
        emit_kernel(fn_raw, sc, sw, None)
        emit_kernel(fn_rep, sc, sw, plan)

        meta_list.append(
            {
                "idx": idx_c,
                "name": name,
                "block_m": bm,
                "mma_version": ver,
                "smem_swizzle": sw,
                "in_borel_coset": eq,
                "xor_shuffles_repair": plan.num_xor_shuffles_pre_reduce,
                "smem_exchanges_repair": plan.num_smem_exchanges_pre_reduce,
                "reg_perm_non_identity": list(plan.reg_perm_indices)
                != list(range(len(plan.reg_perm_indices))),
            }
        )
        launcher_cases.append(
            f"        case {2*idx_c}: {fn_raw}<<<dim3(B, (M + {bm} - 1) / {bm}), 128>>>(X.data_ptr<float>(), Y.data_ptr<float>(), M); break;"
        )
        launcher_cases.append(
            f"        case {2*idx_c + 1}: {fn_rep}<<<dim3(B, (M + {bm} - 1) / {bm}), 128>>>(X.data_ptr<float>(), Y.data_ptr<float>(), M); break;"
        )

    cuda_lines.append("torch::Tensor run_candidate(torch::Tensor X, int kid) {")
    cuda_lines.append("    int B = X.size(0);")
    cuda_lines.append("    int M = X.size(1);")
    cuda_lines.append("    auto Y = torch::empty({B, M}, X.options());")
    cuda_lines.append("    switch (kid) {")
    cuda_lines.extend(launcher_cases)
    cuda_lines.append("    }")
    cuda_lines.append("    return Y;")
    cuda_lines.append("}")
    cuda_lines.append("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {")
    cuda_lines.append('    m.def("run_candidate", &run_candidate, "Run candidate CTA reduction");')
    cuda_lines.append("}")

    return "\n".join(cuda_lines), meta_list, host_timings


@app.function(image=image, gpu="H100", timeout=420)
def run_h100_ablation(cuda_src: str, meta_list: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    import torch
    from torch.utils.cpp_extension import load_inline

    ext = load_inline(
        name="fio_algebra_ablation_ext",
        cpp_sources="",
        cuda_sources=cuda_src,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )

    dev = torch.device("cuda:0")
    B_blocks = 4096  # e.g., 32 query heads x 128 KV pages of width 64
    gen = torch.Generator(device="cpu").manual_seed(20261214)
    base_normal = torch.randn((B_blocks, 128, 64), generator=gen, dtype=torch.float32)
    scales = (2.0 ** torch.randint(-4, 10, (B_blocks, 128, 64), generator=gen)).to(torch.float32)
    X_full = (base_normal * scales).to(dev).contiguous()

    Y_ref_128 = ext.run_candidate(X_full, 0)
    torch.cuda.synchronize()
    ref_m16_u32 = Y_ref_128[:, :16].detach().cpu().view(torch.uint32).numpy()
    ref_m64_u32 = Y_ref_128[:, :64].detach().cpu().view(torch.uint32).numpy()
    ref_m128_u32 = Y_ref_128.detach().cpu().view(torch.uint32).numpy()

    def sha256_arr(arr: np.ndarray) -> str:
        return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

    l2_flush = torch.empty((20 * 1024 * 1024,), dtype=torch.float32, device=dev)
    start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(80)]
    end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(80)]
    X_by_m = {
        16: X_full[:, :16, :].contiguous(),
        64: X_full[:, :64, :].contiguous(),
        128: X_full,
    }

    def bench_kid(X_slice: torch.Tensor, kid: int, cold_l2: bool = True) -> float:
        for _ in range(25):
            ext.run_candidate(X_slice, kid)
        torch.cuda.synchronize()
        for i in range(80):
            if cold_l2:
                l2_flush.zero_()
            start_ev[i].record()
            ext.run_candidate(X_slice, kid)
            end_ev[i].record()
        torch.cuda.synchronize()
        times_us = [start_ev[i].elapsed_time(end_ev[i]) * 1000.0 for i in range(80)]
        return round(float(np.median(times_us)), 2)

    per_candidate: list[dict[str, Any]] = []
    for m_info in meta_list:
        idx = m_info["idx"]
        kid_raw = 2 * idx
        kid_rep = 2 * idx + 1

        row_entry = dict(m_info)
        for m_sz, ref_u32 in ((16, ref_m16_u32), (64, ref_m64_u32), (128, ref_m128_u32)):
            X_m = X_by_m[m_sz]
            y_raw = ext.run_candidate(X_m, kid_raw).detach().cpu().view(torch.uint32).numpy()
            y_rep = ext.run_candidate(X_m, kid_rep).detach().cpu().view(torch.uint32).numpy()
            raw_mismatches = int(np.sum(y_raw != ref_u32))
            rep_mismatches = int(np.sum(y_rep != ref_u32))
            assert rep_mismatches == 0, f"Repaired {m_info['name']} had {rep_mismatches} mismatches at M={m_sz}!"

            us_raw_warm = bench_kid(X_m, kid_raw, cold_l2=False)
            us_rep_warm = bench_kid(X_m, kid_rep, cold_l2=False)
            us_raw_cold = bench_kid(X_m, kid_raw, cold_l2=True)
            us_rep_cold = bench_kid(X_m, kid_rep, cold_l2=True)

            row_entry[f"M{m_sz}"] = {
                "total_elements": int(ref_u32.size),
                "raw_bit_mismatches_vs_M128_ref": raw_mismatches,
                "repaired_bit_mismatches_vs_M128_ref": rep_mismatches,
                "raw_sha256": sha256_arr(y_raw),
                "repaired_sha256": sha256_arr(y_rep),
                "raw_warm_us": us_raw_warm,
                "repaired_warm_us": us_rep_warm,
                "raw_cold_us": us_raw_cold,
                "repaired_cold_us": us_rep_cold,
            }
        per_candidate.append(row_entry)

    def _regime_entry(retained: int, cand: dict[str, Any], k_m: str, prefix: str, mode: str) -> dict[str, Any]:
        mismatches = cand[k_m][f"{prefix}_bit_mismatches_vs_M128_ref"]
        return {
            "candidates_retained": retained,
            "winner": cand["name"],
            "latency_us": cand[k_m][f"{prefix}_{mode}_us"],
            "bit_mismatches": mismatches,
            "bitwise_parity": mismatches == 0,
        }

    regimes: dict[str, Any] = {}
    coset_pool = [c for c in per_candidate if c["in_borel_coset"]]
    for mode in ("warm", "cold"):
        regimes[mode] = {}
        for m_sz in (16, 64, 128):
            k_m = f"M{m_sz}"
            frozen = per_candidate[0]
            best_unres = min(per_candidate, key=lambda c: c[k_m][f"raw_{mode}_us"])
            best_coset = min(coset_pool, key=lambda c: c[k_m][f"raw_{mode}_us"])
            best_repair = min(per_candidate, key=lambda c: c[k_m][f"repaired_{mode}_us"])

            regimes[mode][k_m] = {
                "1_frozen_reference": _regime_entry(1, frozen, k_m, "raw", mode),
                "2_unrestricted_autotune": _regime_entry(len(per_candidate), best_unres, k_m, "raw", mode),
                "3_algebraic_coset_filtering": _regime_entry(len(coset_pool), best_coset, k_m, "raw", mode),
                "4_filtering_plus_repair": _regime_entry(len(per_candidate), best_repair, k_m, "repaired", mode),
            }

    return {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
        "torch_version": str(torch.__version__),
        "workload": {
            "num_blocks": B_blocks,
            "reduction_width_N": 64,
            "tested_M": [16, 64, 128],
            "reference_schedule": "mmav2_BM128_swiz0 at M=128",
        },
        "ref_sha256": {
            "M16": sha256_arr(ref_m16_u32),
            "M64": sha256_arr(ref_m64_u32),
            "M128": sha256_arr(ref_m128_u32),
        },
        "regime_summary": regimes,
        "per_candidate": per_candidate,
    }


@app.local_entrypoint()
def main() -> None:
    cuda_src, meta_list, host_timings = build_cuda_source_and_metadata()
    print("Host timings (us):", host_timings)
    res = run_h100_ablation.remote(cuda_src, meta_list)
    res["host_verifier_timings_us"] = host_timings
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    print(json.dumps(res["regime_summary"], indent=2))
