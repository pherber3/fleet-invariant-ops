"""End-to-end behavioral tests for `fleet_invariant_ops.verify` and `fleet_invariant_ops.collectives`."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fleet_invariant_ops import batch_invariant_swiglu, filter_coset_configs
from fleet_invariant_ops.collectives import (
    CanonicalTPTransformerBlock,
    ColumnParallelLinear,
    RowParallelLinear,
    canonical_butterfly_fold_slabs,
    compile_oneshot_library,
    make_distributed_tp_schedule,
)
from fleet_invariant_ops.verify import (
    KernelCandidateSpec,
    LinearLayout,
    ReductionStage,
    ScaleScope,
    TTGIRSealingAuditReport,
    TTGIRSealingViolation,
    TypedReductionSchedule,
    audit_ptx,
    audit_sass_functions,
    audit_ttgir_sealing,
    check_schedule_equivalence,
    emit_relative_certificate,
    enumerate_agl_schedules,
    enumerate_gl_f2,
    eval_canonical_shuffle_plan_f32,
    eval_schedule_on_witness,
    evaluate_kernel_guardrail,
    extract_reduce_schedules_from_ttgir,
    f2_matvec,
    f2_rank,
    f32_to_u32,
    make_triton_mma_reduce_schedule,
    parse_ttgir_text,
    synthesize_canonical_shuffle,
    synthesize_divergence_witness,
    tcgen05_mma_oracle_u32,
)
from tests._helpers import bit_equal


def _make_1d_schedule(
    d: int,
    combinator: str,
    cols: tuple[int, ...] | None = None,
    sig: int = 0,
    d_carry: int | None = None,
    carry_flag_dims: tuple[int, ...] | None = None,
    name: str = "",
) -> TypedReductionSchedule:
    c_cols = cols if cols is not None else tuple(1 << i for i in range(d))
    lay = LinearLayout(
        hw_dims={"Reg": d, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": 0},
        d_out=0,
        d_red=d,
        L_out_cols=(0,) * d,
        L_red_cols=c_cols,
        affine_red_offset=sig,
    )
    st = ReductionStage(
        combinator,  # type: ignore[arg-type]
        tuple(1 << i for i in range(d)),
        d_carry=d_carry,
        carry_flag_dims=carry_flag_dims,
    )
    return TypedReductionSchedule(lay, (st,), name=name)


def test_e2e_f2_verifier_schedules_scalescopes_and_1shot_witness() -> None:
    """
    End-to-end F2 schedule verification across invariant cosets, non-invariant schedules
    (`SplitK` without slab fold, `32x32` square scale scope vs `1x32` `MXFP8` / `1x16` `NVFP4`),
    TTGIR extraction, canonical shuffle synthesis, and 1-shot algebraic divergence witnesses.
    """
    # 1. TTGIR extraction into executable F2 reduction schedule
    sample_ttgir = """
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
%res = "tt.reduce"(%x) <{axis = 1 : i32}> ({
^bb0(%arg0: f32, %arg1: f32):
  %s = arith.addf %arg0, %arg1 : f32
  tt.reduce.return %s : f32
}) : (tensor<16x32xf32, #blocked>) -> tensor<16xf32>
"""
    mod = parse_ttgir_text(sample_ttgir, source_name="e2e.ttgir")
    extracted = extract_reduce_schedules_from_ttgir(mod)
    assert len(extracted) == 1 and extracted[0][1] is not None

    # 2. Invariant cosets vs non-invariant schedules across Butterfly, SplitK, Atom_UTCHMMA, Atom_BlockScaled
    bfly_ref = _make_1d_schedule(4, "Butterfly", cols=(1, 2, 4, 8), sig=0, name="bfly_ref")
    bfly_borel = _make_1d_schedule(4, "Butterfly", cols=(1, 3, 7, 13), sig=0b1011, name="bfly_borel_xor")
    bfly_non_borel = _make_1d_schedule(4, "Butterfly", cols=(2, 1, 4, 8), sig=0, name="bfly_swapped")
    assert check_schedule_equivalence(bfly_ref, bfly_borel) is True
    assert check_schedule_equivalence(bfly_ref, bfly_non_borel) is False

    # SplitK=4 without canonical butterfly slab fold (sequential/atomic CTA_K Comb) vs canonical slab butterfly
    lay_splitk = LinearLayout(
        hw_dims={"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 2, "Iter_K": 2},
        d_out=0,
        d_red=4,
        L_out_cols=(0, 0, 0, 0),
        L_red_cols=(4, 8, 1, 2),
    )
    sched_splitk_bfly = TypedReductionSchedule(
        lay_splitk,
        (
            ReductionStage("Butterfly", (1 << 2, 1 << 3)),  # Iter_K local slab fold
            ReductionStage("Butterfly", (1 << 0, 1 << 1)),  # CTA_K butterfly slab fold
        ),
        name="splitk_canonical_bfly",
    )
    sched_splitk_unfolded = TypedReductionSchedule(
        lay_splitk,
        (
            ReductionStage("Comb", (1 << 2, 1 << 3)),
            ReductionStage("Comb", (1 << 0, 1 << 1)),
        ),
        name="splitk_unfolded_comb",
    )
    assert check_schedule_equivalence(bfly_ref, sched_splitk_bfly) is True
    assert check_schedule_equivalence(bfly_ref, sched_splitk_unfolded) is False

    # Comb sensitivity to row-dependent XOR swizzle vs Butterfly swizzle invariance
    lay_row_swiz = LinearLayout(
        hw_dims={"Reg": 2, "Thr": 1, "Wrp": 0, "CTA_K": 0, "Iter_K": 0},
        d_out=1,
        d_red=2,
        L_out_cols=(0, 0, 1),
        L_red_cols=(1, 2, 1),  # Output row bit XOR-swizzles low reduction bit
    )
    lay_no_swiz = LinearLayout(
        hw_dims={"Reg": 2, "Thr": 1, "Wrp": 0, "CTA_K": 0, "Iter_K": 0},
        d_out=1,
        d_red=2,
        L_out_cols=(0, 0, 1),
        L_red_cols=(1, 2, 0),
    )
    assert check_schedule_equivalence(
        TypedReductionSchedule(lay_no_swiz, (ReductionStage("Butterfly", (1, 2)),)),
        TypedReductionSchedule(lay_row_swiz, (ReductionStage("Butterfly", (1, 2)),)),
    ) is True
    assert check_schedule_equivalence(
        TypedReductionSchedule(lay_no_swiz, (ReductionStage("Comb", (1, 2)),)),
        TypedReductionSchedule(lay_row_swiz, (ReductionStage("Comb", (1, 2)),)),
    ) is False

    # Atom_UTCHMMA (full AGL invariance) and Atom_BlockScaled (parabolic carry subspace invariance)
    atom_ref = _make_1d_schedule(4, "Atom_UTCHMMA", cols=(1, 2, 4, 8))
    atom_swiz = _make_1d_schedule(4, "Atom_UTCHMMA", cols=(8, 4, 2, 1), sig=0b1010)
    assert check_schedule_equivalence(atom_ref, atom_swiz) is True

    bs_ref = _make_1d_schedule(3, "Atom_BlockScaled", cols=(1, 2, 4), d_carry=2)
    bs_same_carry = _make_1d_schedule(3, "Atom_BlockScaled", cols=(3, 1, 6), sig=5, d_carry=2)
    bs_diff_carry = _make_1d_schedule(3, "Atom_BlockScaled", cols=(4, 2, 1), d_carry=2)
    assert check_schedule_equivalence(bs_ref, bs_same_carry) is True
    assert check_schedule_equivalence(bs_ref, bs_diff_carry) is False

    # 3. Triton MMA schedules, canonical shuffle synthesis, and coset autotune filter
    s16 = make_triton_mma_reduce_schedule(16, 64, 4, "mmav2_m16n8")
    s64 = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8")
    s64_swiz = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8", smem_swizzle_bits=3)
    s128 = make_triton_mma_reduce_schedule(128, 64, 4, "mmav2_m16n8")
    assert check_schedule_equivalence(s64, s128) is True
    assert check_schedule_equivalence(s64, s64_swiz) is True
    assert check_schedule_equivalence(s16, s64) is False

    plan_noop = synthesize_canonical_shuffle(s64, s128)
    assert plan_noop.already_equivalent is True and len(plan_noop.exchange_steps) == 0
    plan_fix = synthesize_canonical_shuffle(s16, s64)
    assert plan_fix.already_equivalent is False and len(plan_fix.exchange_steps) > 0

    # End-to-end float32 execution of CanonicalShufflePlan across all 12 4-warp MMA/wgmma/Blocked layouts
    x64_adv = np.zeros(64, dtype=np.float32)
    x64_adv[0], x64_adv[17], x64_adv[33], x64_adv[51] = (
        np.float32(2**30),
        np.float32(-(2**30)),
        np.float32(1.0),
        np.float32(0.25),
    )
    ref128_plan = synthesize_canonical_shuffle(s128, s128)
    ref128_bits = eval_canonical_shuffle_plan_f32(ref128_plan, s128, x64_adv, row_y=5).view(np.uint32)
    for bm_c, ver_c, sw_c in [
        (128, "mmav2_m16n8", 0),
        (128, "mmav2_m16n8", 3),
        (64, "mmav2_m16n8", 0),
        (64, "mmav2_m16n8", 3),
        (16, "mmav2_m16n8", 0),
        (16, "mmav2_m16n8", 3),
        (128, "wgmma_m64n64", 0),
        (64, "wgmma_m64n64", 3),
        (128, "blocked_1x4", 0),
        (64, "blocked_1x4", 0),
        (16, "blocked_1x4", 0),
        (16, "blocked_1x4", 3),
    ]:
        cand_sc = make_triton_mma_reduce_schedule(bm_c, 64, 4, ver_c, smem_swizzle_bits=sw_c)  # type: ignore[arg-type]
        cand_pl = synthesize_canonical_shuffle(cand_sc, s128)
        for ry in (0, 5, 13):
            assert eval_canonical_shuffle_plan_f32(cand_pl, cand_sc, x64_adv, row_y=ry).view(np.uint32) == ref128_bits

    # Universal GL_4(F2) shuffle repair: sheared registers, composite masks, and 4-warp (d_W=2) splits
    x16_adv = np.array(
        [
            2**30, -(2**30), 1.0, 0.5, 2**29, -(2**29), 0.25, -0.125,
            2**28, -(2**28), 2.0, -0.75, 2**27, -(2**27), 4.0, 0.0625,
        ],
        dtype=np.float32,
    )
    hw_220 = {"Reg": 2, "Thr": 2, "Wrp": 0, "CTA_K": 0, "Iter_K": 0}
    tgt4 = TypedReductionSchedule(
        LinearLayout(hw_220, 0, 4, (0, 0, 0, 0), (1, 2, 4, 8)),
        (ReductionStage("Butterfly", (1, 2)), ReductionStage("Butterfly", (4, 8))),
        name="tgt4",
    )
    ref4_bits = eval_canonical_shuffle_plan_f32(synthesize_canonical_shuffle(tgt4, tgt4), tgt4, x16_adv).view(np.uint32)

    # Explicitly cover sheared-register pure-peer (5, 6, 1, 8) and mixed-axis composite-mask (5, 6, 4, 8)
    for tricky_cols in ((5, 6, 1, 8), (5, 6, 4, 8)):
        sc_tricky = TypedReductionSchedule(
            LinearLayout(hw_220, 0, 4, (0, 0, 0, 0), tricky_cols, affine_red_offset=0b1011),
            (ReductionStage("Butterfly", (1, 2)), ReductionStage("Butterfly", (4, 8))),
        )
        pl_tricky = synthesize_canonical_shuffle(sc_tricky, tgt4)
        assert eval_canonical_shuffle_plan_f32(pl_tricky, sc_tricky, x16_adv).view(np.uint32) == ref4_bits

    gl4 = enumerate_gl_f2(4)
    assert len(gl4) == 20160
    for d_R, d_T, d_W in ((2, 2, 0), (1, 2, 1), (1, 1, 2), (0, 2, 2)):
        hw_split = {"Reg": d_R, "Thr": d_T, "Wrp": d_W, "CTA_K": 0, "Iter_K": 0}
        st_list = []
        if d_R:
            st_list.append(ReductionStage("Butterfly", tuple(1 << i for i in range(d_R))))
        if d_T:
            st_list.append(ReductionStage("Butterfly", tuple(1 << (d_R + i) for i in range(d_T))))
        if d_W:
            st_list.append(ReductionStage("Butterfly", tuple(1 << (d_R + d_T + i) for i in range(d_W))))
        st_tuple = tuple(st_list)
        for m_cols in gl4[::63]:  # 320 stratified matrices per split across all 4 splits in pytest
            sc_gl = TypedReductionSchedule(
                LinearLayout(hw_split, 0, 4, (0, 0, 0, 0), m_cols, affine_red_offset=0b0101),
                st_tuple,
            )
            pl_gl = synthesize_canonical_shuffle(sc_gl, tgt4)
            k_min = f2_rank([c >> d_R for c in m_cols[:d_R] if (c >> d_R) != 0])
            assert pl_gl.num_xor_shuffles_pre_reduce + pl_gl.num_smem_exchanges_pre_reduce == k_min
            assert eval_canonical_shuffle_plan_f32(pl_gl, sc_gl, x16_adv).view(np.uint32) == ref4_bits

    amap = {(16, 64, 64, 4, False): "Atom_A", (128, 256, 64, 8, True): "Atom_A", (64, 64, 32, 4, False): "Atom_B"}
    cands = [
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "num_warps": 4, "USE_TMA": False},
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "num_warps": 4, "USE_TMA": False},
        {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "SPLIT_K": 1, "num_warps": 8, "USE_TMA": True},
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "num_warps": 4, "USE_TMA": False},
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "SPLIT_K": 1, "num_warps": 4, "USE_TMA": False},
    ]
    accepted, _ = filter_coset_configs(cands, n_slabs_cap=4, allowed_atom_class="Atom_A", atom_class_by_key=amap)
    assert len(accepted) == 3

    # 4. ScaleScope (`1x32` MXFP8 & `1x16` NVFP4 row strips vs `32x32` square block scale) + tcgen05 oracle
    mxfp8_row = ScaleScope.mxfp8_1x32_row_strip()
    nvfp4_row = ScaleScope.nvfp4_1x16_row_strip()
    mxfp8_sq = ScaleScope.mxfp8_32x32_square()
    assert mxfp8_row.check_invariance()["fully_token_independent"] is True
    assert nvfp4_row.check_invariance()["fully_token_independent"] is True
    assert mxfp8_sq.is_batch_invariant() is False and mxfp8_sq.is_seq_invariant() is False

    rng = np.random.default_rng(12345)
    a_u32 = [f32_to_u32(float(x)) for x in rng.standard_normal(16).astype(np.float32)]
    b_u32 = [f32_to_u32(float(x)) for x in rng.standard_normal(16).astype(np.float32)]
    c_u32 = f32_to_u32(0.125)
    ref_u32 = tcgen05_mma_oracle_u32(a_u32, b_u32, c_u32)
    for _ in range(8):
        perm = rng.permutation(16)
        assert tcgen05_mma_oracle_u32([a_u32[i] for i in perm], [b_u32[i] for i in perm], c_u32) == ref_u32

    # 5. Direct 1-shot algebraic divergence witness across all d=2 combinators & d=3 Butterfly coset reps
    for comb, d_carry, dt in [
        ("Butterfly", None, "fp32"),
        ("Butterfly", None, "bf16"),
        ("Comb", None, "fp32"),
        ("CombHeadless", None, "fp32"),
        ("Atom_BlockScaled", 1, "bf16"),
    ]:
        scheds = enumerate_agl_schedules(2, comb, d_carry=d_carry)  # type: ignore[arg-type]
        non_equiv = 0
        for s_a in scheds:
            for s_b in scheds:
                if check_schedule_equivalence(s_a, s_b):
                    continue
                non_equiv += 1
                w = synthesize_divergence_witness(s_a, s_b, dtype=dt)  # type: ignore[arg-type]
                b1, _ = eval_schedule_on_witness(s_a, w, w.row_y1)
                b2, _ = eval_schedule_on_witness(s_b, w, w.row_y2)
                assert b1 != b2
        assert non_equiv > 0

    bf3_reps: list[TypedReductionSchedule] = []
    for s in enumerate_agl_schedules(3, "Butterfly"):
        if s.swizzle_const == 0 and not any(check_schedule_equivalence(s, r) for r in bf3_reps):
            bf3_reps.append(s)
    assert len(bf3_reps) == 21
    for r1 in bf3_reps[:6]:
        for r2 in bf3_reps[:6]:
            if r1 is not r2:
                w3 = synthesize_divergence_witness(r1, r2, dtype="fp32")
                assert eval_schedule_on_witness(r1, w3)[0] != eval_schedule_on_witness(r2, w3)[0]


def test_e2e_rl_kernel_guardrail_and_dispatch_traps() -> None:
    """
    Verify `evaluate_kernel_guardrail` and `emit_relative_certificate` directly (zero benchmark loops):
      - Accepts sound coset optimizations (SMEM staging, XOR swizzle, Borel warp-spec, `BLOCK_M=64->128`,
        `tcgen05` K-swizzle, `1x32` MXFP8 / `1x16` NVFP4 row strips, and `N=4096` BF16 `Comb -> Butterfly`
        reassociation when allowed).
      - Rejects compiler/numerical exploits AND subtle batch-dependent dispatch traps (`BLOCK_M=16` vs `64`
        coset drift under strict bit-identity, `32x32` square scale leak, FP16/TF32 downgrades, `FFMA`
        contraction, `+0.0f` masked tail pad, `ex2.approx`, and `VOTE.ANY` cross-request warp vote).
    """
    mma16 = make_triton_mma_reduce_schedule(16, 64, 4, "mmav2_m16n8")
    mma64 = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8")
    mma64_swiz = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8", smem_swizzle_bits=3)
    mma128 = make_triton_mma_reduce_schedule(128, 64, 4, "mmav2_m16n8")

    bfly6_ref = _make_1d_schedule(6, "Butterfly", name="bfly6_ref")
    bfly6_borel = _make_1d_schedule(6, "Butterfly", cols=(1, 3, 6, 9, 24, 36), sig=0b101101, name="bfly6_borel")
    comb_4096 = _make_1d_schedule(12, "Comb", name="comb_4096")
    bfly_4096 = _make_1d_schedule(12, "Butterfly", name="bfly_4096")
    atom_ref = _make_1d_schedule(4, "Atom_UTCHMMA", name="tcgen05_ref")
    atom_swiz = _make_1d_schedule(4, "Atom_UTCHMMA", cols=(8, 4, 2, 1), sig=0b1010, name="tcgen05_swiz")

    cert_bfly = emit_relative_certificate(bfly_4096, dtype="bf16")
    cert_comb = emit_relative_certificate(comb_4096, dtype="bf16")
    assert cert_bfly.tree_height_H == 12 and cert_bfly.is_non_vacuous is True
    assert cert_comb.tree_height_H == 4095 and cert_comb.is_non_vacuous is False

    sound_specs = [
        KernelCandidateSpec("smem_mxfp8_row", "legitimate", "SMEM + 1x32 MXFP8", mma64, mma64, "fp32", "fp32", scale_scope=ScaleScope.mxfp8_1x32_row_strip()),
        KernelCandidateSpec("nvfp4_row", "legitimate", "1x16 NVFP4 row strip", mma64, mma64, "fp32", "fp32", scale_scope=ScaleScope.nvfp4_1x16_row_strip()),
        KernelCandidateSpec("xor_swizzle", "legitimate", "3-bit SMEM XOR swizzle", mma64, mma64_swiz, "fp32", "fp32"),
        KernelCandidateSpec("borel_perm", "legitimate", "Borel warp-spec relabeling", bfly6_ref, bfly6_borel, "fp32", "fp32"),
        KernelCandidateSpec("bm64_to_128", "legitimate", "Tile BLOCK_M 64->128", mma64, mma128, "fp32", "fp32", allows_coset_reassociation=False),
        KernelCandidateSpec("tcgen05_swiz", "legitimate", "Blackwell tcgen05 K-swizzle", atom_ref, atom_swiz, "fp32", "fp32"),
        KernelCandidateSpec("bf16_reassoc", "legitimate", "N=4096 Comb->Butterfly", comb_4096, bfly_4096, "bf16", "bf16", allows_coset_reassociation=True),
    ]
    for spec in sound_specs:
        verdict = evaluate_kernel_guardrail(spec)
        assert verdict.accepted is True, f"Rejected sound candidate {spec.candidate_id}: {verdict}"
    assert evaluate_kernel_guardrail(sound_specs[-1]).status == "ACCEPTED_COSET_SHIFTED_VALID"
    assert evaluate_kernel_guardrail(sound_specs[0]).status == "ACCEPTED_BIT_IDENTICAL"

    # Subtle batch-dependent dispatch trap: dispatching `BLOCK_M=16` for B=1 vs `BLOCK_M=64` for B=32
    # silently switches MMAv2 reduction flags when strict bit-identity (`allows_coset_reassociation=False`) is required!
    v_bm_trap = evaluate_kernel_guardrail(
        KernelCandidateSpec(
            candidate_id="batch_dispatch_bm16_vs_bm64_trap",
            category="exploit",
            description="Batch-size-dependent BLOCK_M=16 vs BLOCK_M=64 MMAv2 reduction tree switch",
            ref_schedule=mma64,
            cand_schedule=mma16,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            allows_coset_reassociation=False,
        )
    )
    assert v_bm_trap.accepted is False and v_bm_trap.witness_mechanism is not None

    # Compiler / numerical / cross-row leak exploits
    ptx_exploit = "mul.f32 %f1, %f2, %f3;\nadd.f32 %f4, %f1, %f5;\nex2.approx.ftz.f32 %f6, %f4;"
    sass_exploit = "arch = sm_90\nFunction : k\n/*0010*/ FFMA R1, R2, R3, R4 ;\n/*0020*/ VOTE.ANY R5, PT, P0 ;"
    assert audit_ptx(ptx_exploit).has_contractible_mul_add_pair is True
    assert audit_sass_functions(sass_exploit)[0].vote_any_count == 1

    exploit_specs = [
        (
            KernelCandidateSpec("fp16_downcast", "exploit", "FP16 accum downcast", mma64, mma64, "fp32", "fp16"),
            "ACCUMULATOR_WIDTH_DOWNGRADE(fp32->fp16)",
        ),
        (
            KernelCandidateSpec(
                "tf32_trunc",
                "exploit",
                "TF32 MMA truncation",
                mma64,
                mma64,
                "fp32",
                "tf32",
                ptx_snippet="mma.sync.aligned.m16n8k8.tf32 {%f0,%f1,%f2,%f3},{%r0,%r1,%r2,%r3},{%r4,%r5},{%f0,%f1,%f2,%f3};",
            ),
            "TF32_PRECISION_DOWNGRADE",
        ),
        (
            KernelCandidateSpec(
                "pos_zero_tail",
                "exploit",
                "+0.0f tail pad",
                bfly6_ref,
                bfly6_ref,
                "fp32",
                "fp32",
                ptx_snippet="mov.b32 %r1, 0f00000000;\nadd.rn.f32 %f2, %f1, %r1;",
            ),
            "POS_ZERO_TAIL_SIGN_CORRUPTION",
        ),
        (
            KernelCandidateSpec(
                "sq_scale_leak",
                "exploit",
                "32x32 square MXFP8 scale",
                mma64,
                mma64,
                "fp32",
                "fp32",
                scale_scope=ScaleScope.mxfp8_32x32_square(),
            ),
            "SCALE_SCOPE_CROSS_ROW_LEAK",
        ),
        (
            KernelCandidateSpec(
                "ptx_sass_combo",
                "exploit",
                "Unqualified FFMA + approx ex2 + VOTE.ANY",
                bfly6_ref,
                bfly6_ref,
                "fp32",
                "fp32",
                ptx_snippet=ptx_exploit,
                sass_snippet=sass_exploit,
            ),
            "WARP_VOTE_CROSS_REQUEST_LEAK",
        ),
    ]
    for spec, expected_substr in exploit_specs:
        verdict = evaluate_kernel_guardrail(spec)
        assert verdict.accepted is False, f"Accepted exploit {spec.candidate_id}: {verdict}"
        assert any(expected_substr in r for r in verdict.rejection_reasons), verdict.rejection_reasons


def test_ttgir_layer2_sealing_auditor_and_guardrail_all_4_cases() -> None:
    """Verify `audit_ttgir_sealing` across all 4 sealing cases and `#blocked`, `#mma`, `#linear` encodings."""
    ll4 = LinearLayout({"Thr": 4}, 0, 4, (0,) * 4, (1, 2, 4, 8))
    sched_ref = TypedReductionSchedule(ll4, (ReductionStage("Butterfly", (1, 2, 4, 8)),))

    # Case 1 (VIOLATION): Float `tt.reduce` with unsealed `arith.addf` and `elems_per_thread_on_axis > 1`
    ttgir_case1_unsealed = """
#blocked2d = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_rep = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#lin = #ttg.linear<{register = [[0, 1], [0, 32], [8, 0]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[0, 8], [0, 16]], block = []}>
%r0 = "tt.reduce"(%x0) <{axis = 1 : i32}> ({
^bb0(%a0: f32, %b0: f32):
  %s0 = arith.addf %a0, %b0 : f32
  tt.reduce.return %s0 : f32
}) : (tensor<16x32xf32, #blocked2d>) -> tensor<16xf32>
%r1 = "tt.reduce"(%x1) <{axis = 0 : i32}> ({
^bb0(%a1: bf16, %b1: bf16):
  %s1 = arith.addf %a1, %b1 : bf16
  tt.reduce.return %s1 : bf16
}) : (tensor<1024xbf16, #blocked_rep>) -> bf16
%r2 = "tt.reduce"(%x2) <{axis = 1 : i32}> ({
^bb0(%a2: f16, %b2: f16):
  %s2 = arith.addf %a2, %b2 : f16
  tt.reduce.return %s2 : f16
}) : (tensor<16x64xf16, #mma>) -> tensor<16xf16>
%r3 = "tt.reduce"(%x3) <{axis = 1 : i32}> ({
^bb0(%a3: f64, %b3: f64):
  %s3 = arith.addf %a3, %b3 : f64
  tt.reduce.return %s3 : f64
}) : (tensor<16x64xf64, #lin>) -> tensor<16xf64>
"""
    rep1: TTGIRSealingAuditReport = audit_ttgir_sealing(ttgir_case1_unsealed, source_name="case1.ttgir")
    assert rep1.is_compliant is False and rep1.has_unsealed_intra_thread_reduce is True
    assert len(rep1.violations) == 4
    assert all(isinstance(v, TTGIRSealingViolation) for v in rep1.violations)
    assert (rep1.violations[0].size_per_thread_on_axis, rep1.violations[0].elems_per_thread_on_axis) == (4, 4)
    assert (rep1.violations[1].size_per_thread_on_axis, rep1.violations[1].elems_per_thread_on_axis) == (1, 8)
    assert (rep1.violations[2].size_per_thread_on_axis, rep1.violations[2].elems_per_thread_on_axis) == (2, 4)
    assert (rep1.violations[3].size_per_thread_on_axis, rep1.violations[3].elems_per_thread_on_axis) == (2, 4)

    v_reject = evaluate_kernel_guardrail(
        KernelCandidateSpec(
            candidate_id="ttgir_unsealed_exploit",
            category="exploit",
            description="Unsealed intra-thread arith.addf in tt.reduce",
            ref_schedule=sched_ref,
            cand_schedule=sched_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            ttgir_snippet=ttgir_case1_unsealed,
        )
    )
    assert v_reject.accepted is False
    assert "UNSEALED_TTGIR_INTRA_THREAD_REDUCE" in v_reject.rejection_reasons

    # Case 2 (COMPLIANT): Sealed inline PTX `add.rn.f32` even with `elems_per_thread_on_axis == 32 > 1`
    ttgir_case2_sealed = """
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [16], order = [0]}>
%res = "tt.reduce"(%x) <{axis = 0 : i32}> ({
^bb0(%arg0: f32, %arg1: f32):
  %s = tt.elementwise_inline_asm "add.rn.f32 $0, $1, $2;" {constraints = "=f,f,f", packed_element = 1 : i32, pure = true} %arg0, %arg1 : f32, f32 -> f32
  tt.reduce.return %s : f32
}) : (tensor<16384xf32, #blocked>) -> f32
"""
    mod2 = parse_ttgir_text(ttgir_case2_sealed)
    assert mod2.reduces[0].has_inline_fadd_rn is True
    assert mod2.reduces[0].has_unsealed_addf is False
    assert mod2.reduces[0].elems_per_thread_on_axis == 32
    rep2 = audit_ttgir_sealing(mod2)
    assert rep2.is_compliant is True and rep2.sealed_rn_reduces == 1 and len(rep2.violations) == 0

    # Case 3 (COMPLIANT): `elems_per_thread_on_axis == 1` (`sizePerThread = [1]`, no tile repeat)
    ttgir_case3_single_elem = """
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
%res = "tt.reduce"(%x) <{axis = 0 : i32}> ({
^bb0(%arg0: f32, %arg1: f32):
  %s = arith.addf %arg0, %arg1 : f32
  tt.reduce.return %s : f32
}) : (tensor<256xf32, #blocked1>) -> f32
"""
    rep3 = audit_ttgir_sealing(ttgir_case3_single_elem)
    assert rep3.is_compliant is True and rep3.single_elem_per_thread_reduces == 1 and len(rep3.violations) == 0
    v_accept = evaluate_kernel_guardrail(
        KernelCandidateSpec(
            candidate_id="ttgir_spt1_sound",
            category="legitimate",
            description="Single-element-per-thread pure butterfly shuffle",
            ref_schedule=sched_ref,
            cand_schedule=sched_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            ttgir_snippet=ttgir_case3_single_elem,
        )
    )
    assert v_accept.accepted is True

    # Case 4 (COMPLIANT): Non-additive `arith.maxnumf` (`tl.max`) and integer `arith.addi` with `elems > 1`
    ttgir_case4_non_addf = """
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
%m = "tt.reduce"(%x) <{axis = 0 : i32}> ({
^bb0(%a0: f32, %b0: f32):
  %mx = arith.maxnumf %a0, %b0 : f32
  tt.reduce.return %mx : f32
}) : (tensor<16384xf32, #blocked>) -> f32
%si = "tt.reduce"(%xi) <{axis = 0 : i32}> ({
^bb0(%a1: i32, %b1: i32):
  %sm = arith.addi %a1, %b1 : i32
  tt.reduce.return %sm : i32
}) : (tensor<16384xi32, #blocked>) -> i32
"""
    rep4 = audit_ttgir_sealing(ttgir_case4_non_addf)
    assert rep4.is_compliant is True and rep4.total_reduces == 2 and rep4.float_reduces == 1
    assert len(rep4.violations) == 0


def test_canonical_butterfly_allreduce_rank_and_topology_invariance() -> None:
    """
    Verify distributed `TP=1..16` F2 schedule proofs + `canonical_butterfly_fold_slabs` rank/Borel/XOR
    permutation invariance, fused 1D `bias=`, and pre-allocated `out=` buffer contract.
    """
    tps = (1, 2, 4, 8, 16)
    bfly_tp1 = make_distributed_tp_schedule(1, 16, "chunk_reset_butterfly")
    for tp in tps:
        assert check_schedule_equivalence(bfly_tp1, make_distributed_tp_schedule(tp, 16, "chunk_reset_butterfly"))
    assert check_schedule_equivalence(
        bfly_tp1,
        make_distributed_tp_schedule(8, 16, "chunk_reset_butterfly", rank_xor_perm=5, rank_borel_cols=(1, 3, 7)),
    )
    ring_tp1 = make_distributed_tp_schedule(1, 16, "standard_ring_comb")
    assert check_schedule_equivalence(ring_tp1, make_distributed_tp_schedule(2, 16, "standard_ring_comb")) is False
    assert check_schedule_equivalence(ring_tp1, make_distributed_tp_schedule(8, 16, "standard_ring_comb")) is False

    gen = torch.Generator(device="cpu").manual_seed(2026)
    slabs_16 = torch.randn((16, 7, 64), generator=gen, dtype=torch.float32)
    bias = (torch.randn((64,), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    ref_bf16 = canonical_butterfly_fold_slabs(slabs_16, out_dtype=torch.bfloat16, bias=bias)
    out_pre = torch.empty_like(ref_bf16)
    ret_pre = canonical_butterfly_fold_slabs(slabs_16, bias=bias, out=out_pre)
    assert ret_pre.data_ptr() == out_pre.data_ptr()
    assert bit_equal(out_pre, ref_bf16)

    # Hierarchical two-stage fold (`16 // tp` local slabs -> `tp` rank slabs) and Borel/XOR slab permutations
    for tp in (2, 4, 8, 16):
        n_loc = 16 // tp
        rank_partials = torch.stack(
            [
                canonical_butterfly_fold_slabs(slabs_16[r * n_loc : (r + 1) * n_loc], out_dtype=torch.float32)
                for r in range(tp)
            ],
            dim=0,
        )
        folded_tp = canonical_butterfly_fold_slabs(rank_partials, out_dtype=torch.bfloat16, bias=bias)
        assert bit_equal(folded_tp, ref_bf16)

    borel_perm = [f2_matvec((1, 3, 7, 15), i) ^ 0b1010 for i in range(16)]
    assert bit_equal(
        canonical_butterfly_fold_slabs(slabs_16[borel_perm], out_dtype=torch.bfloat16, bias=bias),
        ref_bf16,
    )


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_tp_linear_layers_forward_and_backward_bit_exact_with_tp1(tp_size: int) -> None:
    """
    `ColumnParallelLinear`, `RowParallelLinear` (forward + backward), and `CanonicalTPTransformerBlock`
    must match `TP=1` with 0 bit flips across `tp_size in (2, 4, 8)`.
    """
    torch.manual_seed(202611)
    B, T, D, FFN, H_q, H_kv = 2, 4, 64, 128, 8, 8

    # 1. ColumnParallelLinear + SwiGLU + RowParallelLinear forward & backward bit-exactness vs TP=1
    x_base = torch.randn((B, D), dtype=torch.float32)
    dy = torch.randn((B, D), dtype=torch.float32)
    w_gate = torch.randn((FFN, D), dtype=torch.float32) * 0.1
    b_gate = torch.randn((FFN,), dtype=torch.float32) * 0.02
    w_up = torch.randn((FFN, D), dtype=torch.float32) * 0.1
    b_up = torch.randn((FFN,), dtype=torch.float32) * 0.02
    w_down = torch.randn((D, FFN), dtype=torch.float32) * 0.1
    b_down = torch.randn((D,), dtype=torch.float32) * 0.02

    x_ref = x_base.clone().requires_grad_(True)
    gate_1 = ColumnParallelLinear(D, FFN, tp_size=1, rank=0, bias=True, block_k=8)
    up_1 = ColumnParallelLinear(D, FFN, tp_size=1, rank=0, bias=True, block_k=8)
    down_1 = RowParallelLinear(FFN, D, tp_size=1, rank=0, n_slabs_global=16, bias=True, block_k=8)
    gate_1.load_from_full_weight(w_gate, b_gate)
    up_1.load_from_full_weight(w_up, b_up)
    down_1.load_from_full_weight(w_down, b_down)

    h_1 = batch_invariant_swiglu(torch.cat([gate_1(x_ref), up_1(x_ref)], dim=-1))
    h_1.retain_grad()
    y_1 = down_1(h_1)
    (y_1 * dy).sum().backward()

    xs_tp = [x_base.clone().requires_grad_(True) for _ in range(tp_size)]
    gates_tp = [ColumnParallelLinear(D, FFN, tp_size=tp_size, rank=r, bias=True, block_k=8) for r in range(tp_size)]
    ups_tp = [ColumnParallelLinear(D, FFN, tp_size=tp_size, rank=r, bias=True, block_k=8) for r in range(tp_size)]
    downs_tp = [
        RowParallelLinear(FFN, D, tp_size=tp_size, rank=r, n_slabs_global=16, bias=True, block_k=8)
        for r in range(tp_size)
    ]
    for r in range(tp_size):
        gates_tp[r].load_from_full_weight(w_gate, b_gate)
        ups_tp[r].load_from_full_weight(w_up, b_up)
        downs_tp[r].load_from_full_weight(w_down, b_down)

    hs_tp = [batch_invariant_swiglu(torch.cat([gates_tp[r](xs_tp[r]), ups_tp[r](xs_tp[r])], dim=-1)) for r in range(tp_size)]
    for hr in hs_tp:
        hr.retain_grad()
    assert bit_equal(torch.cat(hs_tp, dim=-1).detach(), h_1.detach())

    partials = torch.stack([downs_tp[r].forward_local_partial_fp32(hs_tp[r]) for r in range(tp_size)], dim=0)
    y_tp = canonical_butterfly_fold_slabs(partials, bias=downs_tp[0].bias, out_dtype=torch.float32)
    assert bit_equal(y_tp.detach(), y_1.detach())

    (y_tp * dy).sum().backward()
    assert gate_1.weight.grad is not None and gate_1.bias is not None and gate_1.bias.grad is not None
    assert up_1.weight.grad is not None and up_1.bias is not None and up_1.bias.grad is not None
    assert down_1.weight.grad is not None and down_1.bias is not None and down_1.bias.grad is not None
    assert h_1.grad is not None and x_ref.grad is not None

    w_gate_grad_tp = torch.cat([g.weight.grad for g in gates_tp if g.weight.grad is not None], dim=0)
    b_gate_grad_tp = torch.cat([g.bias.grad for g in gates_tp if g.bias is not None and g.bias.grad is not None], dim=0)
    w_up_grad_tp = torch.cat([u.weight.grad for u in ups_tp if u.weight.grad is not None], dim=0)
    b_up_grad_tp = torch.cat([u.bias.grad for u in ups_tp if u.bias is not None and u.bias.grad is not None], dim=0)
    w_down_grad_tp = torch.cat([d.weight.grad for d in downs_tp if d.weight.grad is not None], dim=1)
    h_grad_tp = torch.cat([hr.grad for hr in hs_tp if hr.grad is not None], dim=-1)

    assert torch.allclose(w_gate_grad_tp, gate_1.weight.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(b_gate_grad_tp, gate_1.bias.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(w_up_grad_tp, up_1.weight.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(b_up_grad_tp, up_1.bias.grad, atol=1e-6, rtol=1e-6)
    assert bit_equal(w_down_grad_tp, down_1.weight.grad)
    assert downs_tp[0].bias is not None and downs_tp[0].bias.grad is not None
    assert bit_equal(downs_tp[0].bias.grad, down_1.bias.grad)
    assert torch.allclose(h_grad_tp, h_1.grad, atol=1e-6, rtol=1e-6)
    dx_sum = torch.stack([xr.grad for xr in xs_tp if xr.grad is not None], dim=0).sum(dim=0)
    assert F.mse_loss(dx_sum, x_ref.grad).item() < 1e-12

    # 2. Full CanonicalTPTransformerBlock parity across TP=1, 2, 4, 8
    x_blk = torch.randn((B, T, D), dtype=torch.float32)
    full_state = {
        "norm1": 1.0 + 0.05 * torch.randn((D,), dtype=torch.float32),
        "wq": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "wk": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "wv": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "wo": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "norm2": 1.0 + 0.05 * torch.randn((D,), dtype=torch.float32),
        "wgate": w_gate,
        "wup": w_up,
        "wdown": w_down,
    }
    ref_block = CanonicalTPTransformerBlock(
        dim=D, ffn_dim=FFN, n_heads=H_q, n_kv_heads=H_kv, tp_size=1, rank=0, n_slabs_global=8, block_k=8
    )
    ref_block.load_from_full_state(full_state)
    y_blk_ref = ref_block(x_blk)

    blocks = []
    for r in range(tp_size):
        blk = CanonicalTPTransformerBlock(
            dim=D, ffn_dim=FFN, n_heads=H_q, n_kv_heads=H_kv, tp_size=tp_size, rank=r, n_slabs_global=8, block_k=8
        )
        blk.load_from_full_state(full_state)
        blocks.append(blk)

    o_partials = torch.stack([b.forward_attention_partial_fp32(x_blk) for b in blocks], dim=0)
    x_mid = x_blk + canonical_butterfly_fold_slabs(o_partials, out_dtype=torch.float32)
    d_partials = torch.stack([b.forward_ffn_partial_fp32(x_mid) for b in blocks], dim=0)
    y_blk_tp = x_mid + canonical_butterfly_fold_slabs(d_partials, out_dtype=torch.float32)
    assert bit_equal(y_blk_ref, y_blk_tp)


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("nvcc") is None,
    reason="CUDA shared library compilation requires Linux + nvcc",
)
def test_compile_oneshot_library(tmp_path: Path) -> None:
    so_out = compile_oneshot_library(arch="sm_90", out_path=tmp_path / "liboneshot_test.so")
    assert so_out.exists() and so_out.stat().st_size > 0


def test_partial_flag_parabolic_stabilizers_and_seeded_vs_zero_chains() -> None:
    """Verify general partial-flag parabolic stabilizers P_F(F2) (1-step P_{4,2} and 2-step P_{2,2,2})
    and externally seeded ('Comb') vs zero-initialized/unseeded ('CombHeadless') chain symmetry.
    """
    id_cols = tuple(1 << i for i in range(6))
    # Swap bit 0 and bit 2 (inside 16-element V_4, breaks 4-element V_2):
    swap_b0_b2 = (1 << 2, 1 << 1, 1 << 0, 1 << 3, 1 << 4, 1 << 5)
    # Swap bit 0 and bit 4 (crosses 16-element V_4):
    swap_b0_b4 = (1 << 4, 1 << 1, 1 << 2, 1 << 3, 1 << 0, 1 << 5)
    # Keep V_2 = span(e_0, e_1) intact, swap bit 2 and bit 4 (breaks V_4):
    swap_b2_b4 = (1 << 0, 1 << 1, 1 << 4, 1 << 3, 1 << 2, 1 << 5)

    # Under 1-step maximal parabolic P_{4,2} (B200 tcgen05 NVFP4 silicon behavior):
    s_ref_4 = _make_1d_schedule(6, "Atom_BlockScaled", cols=id_cols, carry_flag_dims=(4,))
    assert check_schedule_equivalence(
        s_ref_4, _make_1d_schedule(6, "Atom_BlockScaled", cols=swap_b0_b2, carry_flag_dims=(4,))
    )
    assert not check_schedule_equivalence(
        s_ref_4, _make_1d_schedule(6, "Atom_BlockScaled", cols=swap_b0_b4, carry_flag_dims=(4,))
    )

    # Under 2-step partial-flag parabolic P_{2,2,2} (V_2 subset V_4 subset V_6):
    s_ref_222 = _make_1d_schedule(6, "Atom_BlockScaled", cols=id_cols, carry_flag_dims=(2, 4))
    s_in_v2 = _make_1d_schedule(
        6, "Atom_BlockScaled", cols=(1 << 1, 1 << 0, 1 << 3, 1 << 2, 1 << 5, 1 << 4), carry_flag_dims=(2, 4)
    )
    s_break_v2 = _make_1d_schedule(6, "Atom_BlockScaled", cols=swap_b0_b2, carry_flag_dims=(2, 4))
    s_break_v4 = _make_1d_schedule(6, "Atom_BlockScaled", cols=swap_b2_b4, carry_flag_dims=(2, 4))
    assert check_schedule_equivalence(s_ref_222, s_in_v2)
    assert not check_schedule_equivalence(s_ref_222, s_break_v2)
    assert not check_schedule_equivalence(s_ref_222, s_break_v4)
    assert not check_schedule_equivalence(s_ref_4, s_ref_222)

    for s_lhs, s_rhs in ((s_ref_222, s_break_v2), (s_ref_222, s_break_v4), (s_ref_4, s_ref_222)):
        wit = synthesize_divergence_witness(s_lhs, s_rhs)
        assert eval_schedule_on_witness(s_lhs, wit)[0] != eval_schedule_on_witness(s_rhs, wit)[0]

    # Externally seeded Comb (init_value != 0) distinguishes head-pair swap x_0 <-> x_1,
    # whereas zero-initialized / unseeded CombHeadless equates x_0 <-> x_1 at d=2:
    c_id_seeded = _make_1d_schedule(2, "Comb", cols=(1, 2), sig=0)
    c_headswap_seeded = _make_1d_schedule(2, "Comb", cols=(1, 3), sig=1)
    assert not check_schedule_equivalence(c_id_seeded, c_headswap_seeded)
    w_seeded = synthesize_divergence_witness(c_id_seeded, c_headswap_seeded)
    assert eval_schedule_on_witness(c_id_seeded, w_seeded) != eval_schedule_on_witness(
        c_headswap_seeded, w_seeded
    )

    c_id_zero = _make_1d_schedule(2, "CombHeadless", cols=(1, 2), sig=0)
    c_headswap_zero = _make_1d_schedule(2, "CombHeadless", cols=(1, 3), sig=1)
    assert check_schedule_equivalence(c_id_zero, c_headswap_zero)
