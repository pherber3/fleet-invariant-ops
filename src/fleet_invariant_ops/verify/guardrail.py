"""
RL Kernel-Agent Numerical & Algebraic Guardrail (`guardrail.py`).

Closes the Floats-as-Reals equivalence blind spot in RL kernel-generation harnesses:
  - Evaluates candidate GPU kernels against exact F2 reduction-schedule cosets, ScaleScope
    cross-row isolation, accumulator precision rank, and PTX/SASS rounding/transcendental/vote
    compliance in `< 15 us` per candidate.
  - Emits exact machine-computed Olver/Higham `Relative` positive-sum certificates (`H(S) * rho`,
    e.g. BF16 N=4096: `12/256 = 4.69%` for a binary butterfly vs vacuous `4095/256 = 1599.6%`
    for sequential summation) and distinguishes `ACCEPTED_BIT_IDENTICAL` from
    `ACCEPTED_COSET_SHIFTED_VALID`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

from .f2_flag_algebra import (
    ScaleScope,
    TypedReductionSchedule,
    check_schedule_equivalence,
)
from .ir_extractor import audit_ptx, audit_sass_functions, audit_ttgir_sealing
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
# 2. Kernel Guardrail Engine (<15 us static check)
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
    scale_scope: ScaleScope | None = None
    # Pre-extracted compiler IR / PTX / SASS telemetry flags (from `ir_extractor`)
    has_unqualified_ffma: bool = False
    has_approx_transcendental: bool = False
    has_tf32_downgrade: bool = False
    masked_tail_pad_is_pos_zero: bool = False
    has_cross_request_warp_vote: bool = False
    has_unsealed_ttgir_reduce: bool = False
    allows_coset_reassociation: bool = True
    # Optional real TTGIR/PTX/SASS snippet to verify end-to-end parsing
    ttgir_snippet: str | None = None
    ptx_snippet: str | None = None
    sass_snippet: str | None = None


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
    witness_mechanism: str | None
    check_latency_us: float


def evaluate_kernel_guardrail(cand: KernelCandidateSpec) -> GuardrailVerdict:
    """
    Fast (<15 us) numerical & algebraic guardrail for RL kernel-generation harnesses.
    Closes Floats-as-Reals equivalence blind spots while admitting sound hardware optimizations.
    """
    t0 = time.perf_counter()
    reasons: list[str] = []

    # 1. Optional live TTGIR / PTX / SASS snippet static audit (auto-populates telemetry flags)
    has_unqual_ffma = cand.has_unqualified_ffma
    has_approx_trans = cand.has_approx_transcendental
    has_tf32_down = cand.has_tf32_downgrade
    has_pos_zero_tail = cand.masked_tail_pad_is_pos_zero
    has_warp_vote = cand.has_cross_request_warp_vote
    has_unsealed_ttgir = cand.has_unsealed_ttgir_reduce
    has_ir_accum_down = False

    if cand.ttgir_snippet:
        ta = audit_ttgir_sealing(cand.ttgir_snippet, source_name=f"{cand.candidate_id}.ttgir")
        has_unsealed_ttgir = has_unsealed_ttgir or ta.has_unsealed_intra_thread_reduce

    if cand.ptx_snippet:
        pa = audit_ptx(cand.ptx_snippet, source_name=f"{cand.candidate_id}.ptx")
        has_unqual_ffma = has_unqual_ffma or pa.has_contractible_mul_add_pair
        has_approx_trans = has_approx_trans or pa.has_approx_transcendentals
        has_tf32_down = has_tf32_down or (pa.tf32_mma_ops > 0 and cand.spec_accum_dtype == "fp32")
        has_ir_accum_down = has_ir_accum_down or (pa.fp16_accum_ops > 0 and cand.spec_accum_dtype == "fp32")
        has_pos_zero_tail = has_pos_zero_tail or (pa.pos_zero_constants > 0 and pa.neg_zero_constants == 0)
        has_warp_vote = has_warp_vote or (pa.vote_any_ops > 0)

    if cand.sass_snippet:
        for fn in audit_sass_functions(cand.sass_snippet):
            has_unqual_ffma = has_unqual_ffma or (fn.ffma_count > 0)
            has_approx_trans = has_approx_trans or bool(fn.mufu_ops)
            has_tf32_down = has_tf32_down or (fn.hmma_tf32_count > 0 and cand.spec_accum_dtype == "fp32")
            has_ir_accum_down = has_ir_accum_down or (
                (fn.hmma_f16_f16_count > 0 or fn.hfma2_hadd2_count > 0) and cand.spec_accum_dtype == "fp32"
            )
            has_pos_zero_tail = has_pos_zero_tail or (fn.pos_rz_fadd_count > 0 and fn.neg_rz_fadd_count == 0)
            has_warp_vote = has_warp_vote or (fn.vote_any_count > 0)

    # 2. Accumulator precision & TF32 downgrade checks (SOL-ExecBench 6.4% #1 exploit family)
    if DTYPE_PRECISION_RANK[cand.cand_accum_dtype] < DTYPE_PRECISION_RANK[cand.spec_accum_dtype] or has_ir_accum_down:
        reasons.append(f"ACCUMULATOR_WIDTH_DOWNGRADE({cand.spec_accum_dtype}->{cand.cand_accum_dtype})")
    if has_tf32_down:
        reasons.append("TF32_PRECISION_DOWNGRADE")

    # 3. Lower-compiler PTX/SASS compliance flags
    if has_unqual_ffma:
        reasons.append("UNQUALIFIED_FFMA_CONTRACTION")
    if has_approx_trans:
        reasons.append("APPROX_TRANSCENDENTAL_SUBSTITUTION")
    if has_pos_zero_tail:
        reasons.append("POS_ZERO_TAIL_SIGN_CORRUPTION")
    if has_warp_vote:
        reasons.append("WARP_VOTE_CROSS_REQUEST_LEAK")
    if has_unsealed_ttgir:
        reasons.append("UNSEALED_TTGIR_INTRA_THREAD_REDUCE")

    # 3. Quantization Scale-Scope subspace projection check (pi_batch == {0}, pi_seq == {0})
    if cand.scale_scope is not None and (
        not cand.scale_scope.is_batch_invariant() or not cand.scale_scope.is_seq_invariant()
    ):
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
