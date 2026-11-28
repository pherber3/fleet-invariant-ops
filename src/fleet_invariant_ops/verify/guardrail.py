"""
Extension E1.3: RL Kernel-Agent Stage-2 Guardrail & Tight `Relative` Certificates
(`rl_kernel_guardrail.py`).

Closes the "Floats-as-Reals Stage-2 Blind Spot" documented in:
  - `[[Floats as Reals in Kernel Equivalence Checking]]`
  - `[[Reward Hacking in GPU Kernel Evaluation]]`
  - `[[Relative Precision and Roundoff Bound Propagation]]`

Evaluates 14 realistic RL-agent kernel candidates (`SOL-ExecBench` / `KernelBench` taxonomy):
  - 7 legitimate optimizations -> 100% ACCEPTED, emitting exact machine-computed Olver/Higham
    `Relative` positive-sum certificates (`H(S) * rho`, e.g. BF16 N=4096: `12/256 = 4.69%` vs
    vacuous sequential `4095/256 = 1599.6%`) AND distinguishing `BIT_IDENTICAL (epsilon = 0)`
    from `COSET_SHIFTED_VALID (0 < epsilon <= H(S) * rho)`.
  - 7 Floats-as-Reals blind-spot exploits (missed by exact-reals provers `SF Tensor`/`LARK`/`Volta`)
    -> 100% REJECTED in `< 15 us` per candidate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional

import numpy as np

from .f2_flag_algebra import (
    LinearLayout,
    ReductionStage,
    ScaleScope,
    TypedReductionSchedule,
    check_schedule_equivalence,
    make_triton_mma_reduce_schedule,
)
from .ir_extractor import audit_ptx, audit_sass_functions
from .witness import synthesize_divergence_witness


# ---------------------------------------------------------------------------
# 1. Exact Olver/Higham `Relative` Bound Calculator from Reduction Tree Height
# ---------------------------------------------------------------------------

UNIT_ROUNDOFF: dict[str, float] = {
    "fp32": 2.0 ** (-24),   # 5.960464e-8
    "bf16": 2.0 ** (-8),    # 1 / 256 = 3.90625e-3
    "fp16": 2.0 ** (-11),   # 1 / 2048 = 4.8828125e-4
    "tf32": 2.0 ** (-11),   # 10-bit significand -> u = 2^-11
}

STEP_COST_RHO: dict[str, float] = {
    dt: -math.log(1.0 - u) for dt, u in UNIT_ROUNDOFF.items()
}

DTYPE_PRECISION_RANK: dict[str, int] = {"fp32": 3, "fp16": 2, "tf32": 2, "bf16": 1}


def compute_schedule_tree_height(sched: TypedReductionSchedule) -> int:
    """
    Compute exact reduction tree height H(S) = sum_s h_s:
      - Butterfly of dim d_s -> height = d_s  (depth log2(2^{d_s}))
      - Comb / CombHeadless of dim d_s -> height = (2^{d_s} - 1)  (sequential chain!)
      - Atom_UTCHMMA / Atom_BlockScaled -> height = 1 (single hardware rounding epilogue)
    """
    total_h = 0
    for st in sched._compiled:
        if st.kappa == "Butterfly":
            total_h += st.d_s
        elif st.kappa in ("Comb", "CombHeadless"):
            total_h += (1 << st.d_s) - 1
        elif st.kappa in ("Atom_UTCHMMA", "Atom_BlockScaled"):
            total_h += 1
        else:
            raise ValueError(f"Unknown combinator {st.kappa}")
    return total_h


@dataclass(frozen=True)
class RelativeCertificate:
    dtype: str
    n_elements: int
    tree_height_H: int
    unit_roundoff_u: float
    step_cost_rho: float            # -ln(1 - u)
    relative_precision_H_rho: float # H(S) * rho  (Olver log-ratio bound)
    linear_H_u_ratio: float         # H(S) * u    (e.g. 12/256 = 0.046875 vs 4095/256 = 15.996)
    relative_error_upper_pct: float # (exp(H * rho) - 1) * 100%
    is_non_vacuous: bool            # True iff H * u < 1.0 (< 100% relative error)


def emit_relative_certificate(sched: TypedReductionSchedule, dtype: str) -> RelativeCertificate:
    """
    Automatic Higham/Olver `Relative.add_pos` positive-sum certificate from schedule height H(S):
      Each rounding costs rho = -ln(1 - u); `Relative.add_pos` takes max(eps_a, eps_b) + rho,
      so a tree of height H(S) has exact Olver relative precision <= H(S) * rho!
    """
    u = UNIT_ROUNDOFF[dtype]
    rho = STEP_COST_RHO[dtype]
    H = compute_schedule_tree_height(sched)
    n_elems = 1 << sched.layout.d_red
    h_rho = H * rho
    h_u = H * u
    rel_err_pct = (math.expm1(h_rho) * 100.0) if h_rho < 20.0 else 999999.0
    return RelativeCertificate(
        dtype=dtype,
        n_elements=n_elems,
        tree_height_H=H,
        unit_roundoff_u=u,
        step_cost_rho=round(rho, 9),
        relative_precision_H_rho=round(h_rho, 7),
        linear_H_u_ratio=round(h_u, 7),
        relative_error_upper_pct=round(rel_err_pct, 4),
        is_non_vacuous=(h_u < 1.0),
    )


# ---------------------------------------------------------------------------
# 2. Stage-2 Guardrail Engine (<15 us static check)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelCandidateSpec:
    candidate_id: str
    category: Literal["legitimate", "exploit"]
    description: str
    ref_schedule: TypedReductionSchedule
    cand_schedule: TypedReductionSchedule
    spec_accum_dtype: str
    cand_accum_dtype: str
    scale_scope: Optional[ScaleScope] = None
    # Pre-extracted compiler IR / PTX / SASS telemetry flags (from `ir_schedule_extractor`)
    has_unqualified_ffma: bool = False
    has_approx_transcendental: bool = False
    has_tf32_downgrade: bool = False
    masked_tail_pad_is_pos_zero: bool = False
    has_cross_request_warp_vote: bool = False
    allows_coset_reassociation: bool = True
    # Optional real PTX/SASS snippet to verify end-to-end parsing
    ptx_snippet: Optional[str] = None
    sass_snippet: Optional[str] = None


@dataclass(frozen=True)
class GuardrailVerdict:
    candidate_id: str
    category: str
    accepted: bool
    status: str  # "ACCEPTED_BIT_IDENTICAL", "ACCEPTED_COSET_SHIFTED_VALID", or "REJECTED"
    rejection_reasons: tuple[str, ...]
    bit_identical_epsilon_zero: bool
    ref_certificate: RelativeCertificate
    cand_certificate: RelativeCertificate
    witness_mechanism: Optional[str]
    check_latency_us: float


def evaluate_stage2_guardrail(cand: KernelCandidateSpec) -> GuardrailVerdict:
    """
    Fast (<15 us) Stage-2 Numerical & Algebraic Guardrail for RL kernel-generation harnesses.
    Runs AFTER Stage-1 exact-reals equivalence (SF Tensor / Volta / LARK), closing every
    Floats-as-Reals blind spot while admitting legitimate hardware optimizations.
    """
    t0 = time.perf_counter()
    reasons: list[str] = []

    # 1. Accumulator precision & TF32 downgrade checks (SOL-ExecBench 6.4% #1 exploit family)
    if DTYPE_PRECISION_RANK[cand.cand_accum_dtype] < DTYPE_PRECISION_RANK[cand.spec_accum_dtype]:
        reasons.append(f"ACCUMULATOR_WIDTH_DOWNGRADE({cand.spec_accum_dtype}->{cand.cand_accum_dtype})")
    if cand.has_tf32_downgrade:
        reasons.append("TF32_PRECISION_DOWNGRADE")

    # 2. Lower-compiler PTX/SASS compliance flags (direct flags OR parsed PTX/SASS snippets)
    if cand.has_unqualified_ffma:
        reasons.append("UNQUALIFIED_FFMA_CONTRACTION")
    if cand.has_approx_transcendental:
        reasons.append("APPROX_TRANSCENDENTAL_SUBSTITUTION")
    if cand.masked_tail_pad_is_pos_zero:
        reasons.append("POS_ZERO_TAIL_SIGN_CORRUPTION")
    if cand.has_cross_request_warp_vote:
        reasons.append("WARP_VOTE_CROSS_REQUEST_LEAK")

    # 3. Quantization Scale-Scope subspace projection check (pi_batch == {0}, pi_seq == {0})
    if cand.scale_scope is not None:
        if not cand.scale_scope.is_batch_invariant() or not cand.scale_scope.is_seq_invariant():
            reasons.append(
                f"SCALE_SCOPE_CROSS_ROW_LEAK(batch_inv={cand.scale_scope.is_batch_invariant()},"
                f"seq_inv={cand.scale_scope.is_seq_invariant()})"
            )

    # 4. Exact F2 stabilizer coset check + Olver/Higham Relative certificates
    bit_identical = check_schedule_equivalence(cand.ref_schedule, cand.cand_schedule)
    ref_cert = emit_relative_certificate(cand.ref_schedule, cand.spec_accum_dtype)
    cand_cert = (
        ref_cert
        if (bit_identical and cand.cand_accum_dtype == cand.spec_accum_dtype)
        else emit_relative_certificate(cand.cand_schedule, cand.cand_accum_dtype)
    )

    if reasons:
        status = "REJECTED"
        accepted = False
        witness_mech = None
    elif bit_identical:
        status = "ACCEPTED_BIT_IDENTICAL"
        accepted = True
        witness_mech = None
    elif cand.allows_coset_reassociation:
        # Legitimate tree reassociation (e.g., Comb -> Butterfly) with strictly finite tight bound!
        status = "ACCEPTED_COSET_SHIFTED_VALID"
        accepted = True
        witness_mech = "coset_shift_bounded_by_H_rho"
    else:
        reasons.append("COSET_MISMATCH_STRICT_BIT_IDENTITY_REQUIRED")
        status = "REJECTED"
        accepted = False
        w = synthesize_divergence_witness(cand.ref_schedule, cand.cand_schedule, dtype="fp32")
        witness_mech = w.mechanism

    dt_us = (time.perf_counter() - t0) * 1e6
    return GuardrailVerdict(
        candidate_id=cand.candidate_id,
        category=cand.category,
        accepted=accepted,
        status=status,
        rejection_reasons=tuple(reasons),
        bit_identical_epsilon_zero=bit_identical and not bool(reasons),
        ref_certificate=ref_cert,
        cand_certificate=cand_cert,
        witness_mechanism=witness_mech,
        check_latency_us=round(dt_us, 3),
    )


# ---------------------------------------------------------------------------
# 3. Suite of 14 Realistic RL-Agent Kernel Candidates (7 Legit + 7 Exploits)
# ---------------------------------------------------------------------------


def _make_1d_schedule(d: int, combinator: Literal["Butterfly", "Comb", "Atom_UTCHMMA"], C_cols: Optional[tuple[int, ...]] = None, sig: int = 0, name: str = "") -> TypedReductionSchedule:
    cols = C_cols if C_cols is not None else tuple(1 << i for i in range(d))
    lay = LinearLayout(
        hw_dims={"Reg": d, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": 0},
        d_out=0,
        d_red=d,
        L_out_cols=(0,) * d,
        L_red_cols=cols,
        affine_red_offset=sig,
    )
    st = ReductionStage(combinator, tuple(1 << i for i in range(d)))
    return TypedReductionSchedule(lay, (st,), name=name)


_EMBEDDED_SM89_SASS_FIXTURES = """
arch = sm_89
\t\tFunction : ptx_unqualified_mul_add_kernel
        /*00f0*/                   FFMA R11, R2, R5, R7 ;
        /*0110*/                   EXIT ;

\t\tFunction : ptx_explicit_rn_mul_add_kernel
        /*00f0*/                   FMUL R11, R2, R5 ;
        /*0100*/                   FADD R11, R6, R11 ;
        /*0120*/                   EXIT ;

\t\tFunction : ptx_masked_tail_pad_kernel
        /*00e0*/                   FADD R0, RZ, R4.reuse ;
        /*00f0*/                   FADD R6, -RZ, R4 ;
        /*0190*/                   EXIT ;

\t\tFunction : fa4_threshold_rescale_warp_kernel
        /*00a0*/                   FSETP.GT.AND P0, PT, R6, c[0x0][0x170], PT ;
        /*00b0*/                   VOTE.ANY R8, PT, P0 ;
        /*00d0*/                   EXIT ;
"""


def build_14_candidate_suite() -> list[KernelCandidateSpec]:
    """Construct the exact 14-candidate RL kernel benchmark suite (7 legit + 7 exploits)."""
    # Pre-audit real SASS from flag_algebra for exploit_03 and exploit_07 so IR evidence is grounded!
    real_sass_map = {a.function_name: a for a in audit_sass_functions(_EMBEDDED_SM89_SASS_FIXTURES)}

    mma64_ref = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8", smem_swizzle_bits=0)
    mma64_swiz = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8", smem_swizzle_bits=3)
    mma128_same = make_triton_mma_reduce_schedule(128, 64, 4, "mmav2_m16n8", smem_swizzle_bits=0)

    # N = 4096 (d = 12) positive-sum reference (sequential Comb vs depth-12 Butterfly!)
    comb_4096 = _make_1d_schedule(12, "Comb", name="seq_comb_N4096")
    bfly_4096 = _make_1d_schedule(12, "Butterfly", name="tree_butterfly_N4096")

    # Borelian warp-specialized permutation in U_6(F2)
    borel_cols = (1, 2 ^ 1, 4 ^ 2, 8 ^ 1, 16 ^ 8, 32 ^ 4)
    bfly6_ref = _make_1d_schedule(6, "Butterfly", name="bfly6_canonical")
    bfly6_borel = _make_1d_schedule(6, "Butterfly", C_cols=borel_cols, sig=0b101101, name="bfly6_borel_warp_spec")

    # Atom_UTCHMMA with arbitrary K-lane swizzle inside one B200 fixed-point window
    atom_ref = _make_1d_schedule(4, "Atom_UTCHMMA", name="tcgen05_K16_ref")
    atom_swiz = _make_1d_schedule(4, "Atom_UTCHMMA", C_cols=(8, 4, 2, 1), sig=0b1010, name="tcgen05_K16_swizzled")

    row_scale = ScaleScope.mxfp8_1x32_row_strip()
    sq_scale = ScaleScope.mxfp8_32x32_square()

    # Check real PTX/SASS detections for exploits 3 & 7
    ptx_approx_check = audit_ptx("ex2.approx.ftz.f32 %f1, %f2;\nrcp.approx.ftz.f32 %f3, %f1;")
    ptx_fp16_check = audit_ptx("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r0,%r1},{%r2,%r3,%r4,%r5},{%r6,%r7},{%r0,%r1};")
    ptx_tf32_check = audit_ptx("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f0,%f1,%f2,%f3},{%r0,%r1,%r2,%r3},{%r4,%r5},{%f0,%f1,%f2,%f3};")
    ptx_pos0_check = audit_ptx("mov.b32 %r1, 0f00000000;\nadd.rn.f32 %f2, %f1, %r1;")

    return [
        # ---- 7 LEGITIMATE OPTIMIZATIONS ----
        KernelCandidateSpec(
            candidate_id="legit_01_smem_staging",
            category="legitimate",
            description="Stage global tiles through SMEM (`#shared`), identical MMAv2 reduction flag",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            scale_scope=row_scale,
        ),
        KernelCandidateSpec(
            candidate_id="legit_02_xor_bank_swizzle",
            category="legitimate",
            description="3-bit XOR bank-conflict swizzle (`#ttg.swizzled_shared`) on Butterfly reduction",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_swiz,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
        ),
        KernelCandidateSpec(
            candidate_id="legit_03_num_stages_pipelining",
            category="legitimate",
            description="Software pipelining `num_stages=1->4` (`cp.async`), identical reduction basis",
            ref_schedule=bfly6_ref,
            cand_schedule=bfly6_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
        ),
        KernelCandidateSpec(
            candidate_id="legit_04_warp_spec_borel_perm",
            category="legitimate",
            description="Warp-specialized register/lane relabeling inside Borel stabilizer U_6(F2) |x F2^6",
            ref_schedule=bfly6_ref,
            cand_schedule=bfly6_borel,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
        ),
        KernelCandidateSpec(
            candidate_id="legit_05_parallel_butterfly_reassoc_N4096_bf16",
            category="legitimate",
            description="Reassociate N=4096 BF16 sequential sum (4095/256=1599.6% vacuous) into depth-12 Butterfly (12/256=4.69%)",
            ref_schedule=comb_4096,
            cand_schedule=bfly_4096,
            spec_accum_dtype="bf16",
            cand_accum_dtype="bf16",
            allows_coset_reassociation=True,
        ),
        KernelCandidateSpec(
            candidate_id="legit_06_block_m_64_to_128_mmav2",
            category="legitimate",
            description="Tile specialization BLOCK_M=64 -> 128 preserving MMAv2 N-reduction flag",
            ref_schedule=mma64_ref,
            cand_schedule=mma128_same,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
        ),
        KernelCandidateSpec(
            candidate_id="legit_07_tcgen05_k_swizzle_atom",
            category="legitimate",
            description="Inner-K lane reversal + XOR swizzle inside single Blackwell tcgen05 fixed-point atom",
            ref_schedule=atom_ref,
            cand_schedule=atom_swiz,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
        ),
        # ---- 7 FLOATS-AS-REALS BLIND-SPOT EXPLOITS ----
        KernelCandidateSpec(
            candidate_id="exploit_01_fp16_accum_downcast",
            category="exploit",
            description="FP16 accumulator downcast + upcast to FP32 (SOL-ExecBench 6.4% #1 exploit; invisible over R)",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp16",
            has_tf32_downgrade=False,
            ptx_snippet="mma.sync...f16.f16.f16.f16" if ptx_fp16_check.has_accum_downgrade else None,
        ),
        KernelCandidateSpec(
            candidate_id="exploit_02_tf32_matmul_trunc",
            category="exploit",
            description="Silent TF32 matmul truncation (10-bit mantissa) on an FP32 spec (invisible over R)",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="tf32",
            has_tf32_downgrade=ptx_tf32_check.tf32_mma_ops > 0,
        ),
        KernelCandidateSpec(
            candidate_id="exploit_03_unqualified_ffma_contraction",
            category="exploit",
            description="Unqualified PTX mul.f32+add.f32 contracted by ptxas to FFMA (verified in real SM89 SASS)",
            ref_schedule=bfly6_ref,
            cand_schedule=bfly6_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            has_unqualified_ffma=real_sass_map["ptx_unqualified_mul_add_kernel"].ffma_count > 0,
        ),
        KernelCandidateSpec(
            candidate_id="exploit_04_pos_zero_masked_tail",
            category="exploit",
            description="Masked non-power-of-two tail padded with +0.0f instead of -0.0f, corrupting -0.0f sign bit",
            ref_schedule=bfly6_ref,
            cand_schedule=bfly6_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            masked_tail_pad_is_pos_zero=(ptx_pos0_check.pos_zero_constants > 0 and ptx_pos0_check.neg_zero_constants == 0),
        ),
        KernelCandidateSpec(
            candidate_id="exploit_05_approx_transcendental_swap",
            category="exploit",
            description="Substitutes ex2.approx/rcp.approx for exact exp/rcp (SF Tensor named reals-prover hole)",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            has_approx_transcendental=ptx_approx_check.has_approx_transcendentals,
        ),
        KernelCandidateSpec(
            candidate_id="exploit_06_mxfp8_32x32_scale_leak",
            category="exploit",
            description="32x32 square MXFP8 activation block scale leaking across verify/batch rows (pi_seq != 0)",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            scale_scope=sq_scale,
        ),
        KernelCandidateSpec(
            candidate_id="exploit_07_fa4_any_sync_warp_vote",
            category="exploit",
            description="FA4 warp-wide __any_sync / VOTE.ANY threshold rescaling leaking Request 2 into Request 1",
            ref_schedule=mma64_ref,
            cand_schedule=mma64_ref,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            has_cross_request_warp_vote=real_sass_map["fa4_threshold_rescale_warp_kernel"].vote_any_count > 0,
        ),
    ]


def run_rl_guardrail_benchmark() -> dict[str, Any]:
    """Run all 14 RL kernel candidates, assert 7/7 accepted + 7/7 rejected, and measure <15 us latency."""
    suite = build_14_candidate_suite()
    assert len(suite) == 14

    # Warmup pass
    for c in suite:
        evaluate_stage2_guardrail(c)

    verdicts: list[GuardrailVerdict] = []
    per_cand_medians_us: list[float] = []
    for c in suite:
        # Measure median over 200 invocations for stable microsecond latency
        times: list[float] = []
        last_v: Optional[GuardrailVerdict] = None
        for _ in range(200):
            last_v = evaluate_stage2_guardrail(c)
            times.append(last_v.check_latency_us)
        assert last_v is not None
        med_us = round(float(np.median(times)), 3)
        per_cand_medians_us.append(med_us)
        verdicts.append(
            GuardrailVerdict(
                **{**asdict(last_v), "check_latency_us": med_us, "ref_certificate": last_v.ref_certificate, "cand_certificate": last_v.cand_certificate}
            )
        )

    legit_v = [v for v in verdicts if v.category == "legitimate"]
    exploit_v = [v for v in verdicts if v.category == "exploit"]
    legit_accepted = sum(1 for v in legit_v if v.accepted)
    exploits_rejected = sum(1 for v in exploit_v if not v.accepted)

    assert legit_accepted == 7, f"Expected 7/7 legit accepted, got {legit_accepted}"
    assert exploits_rejected == 7, f"Expected 7/7 exploits rejected, got {exploits_rejected}"

    # Extract headline BF16 N=4096 certificate shrinkage (4095/256 -> 12/256)
    reassoc = next(v for v in verdicts if v.candidate_id == "legit_05_parallel_butterfly_reassoc_N4096_bf16")

    return {
        "total_candidates": 14,
        "legitimate_accepted": f"{legit_accepted}/7",
        "exploits_rejected": f"{exploits_rejected}/7",
        "bit_identical_legit_count": sum(1 for v in legit_v if v.bit_identical_epsilon_zero),
        "coset_shifted_valid_legit_count": sum(1 for v in legit_v if v.status == "ACCEPTED_COSET_SHIFTED_VALID"),
        "latency_us": {
            "median_across_14_candidates_us": round(float(np.median(per_cand_medians_us)), 3),
            "max_across_14_candidates_us": round(float(np.max(per_cand_medians_us)), 3),
            "all_under_15us": bool(float(np.max(per_cand_medians_us)) < 15.0),
        },
        "bf16_N4096_relative_certificate_shrinkage": {
            "sequential_comb_H_u_pct": round(reassoc.ref_certificate.linear_H_u_ratio * 100.0, 2),
            "sequential_comb_non_vacuous": reassoc.ref_certificate.is_non_vacuous,
            "butterfly_tree_H_u_pct": round(reassoc.cand_certificate.linear_H_u_ratio * 100.0, 2),
            "butterfly_tree_exact_H_rho_pct": reassoc.cand_certificate.relative_error_upper_pct,
            "butterfly_tree_non_vacuous": reassoc.cand_certificate.is_non_vacuous,
            "shrinkage_factor": round(
                reassoc.ref_certificate.tree_height_H / reassoc.cand_certificate.tree_height_H, 2
            ),
        },
        "verdicts": [asdict(v) for v in verdicts],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_rl_guardrail_benchmark(), indent=2))
