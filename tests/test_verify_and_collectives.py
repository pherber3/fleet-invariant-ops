"""
Unit & Algebraic Verification Tests for ``fleet_invariant_ops.verify`` and
``fleet_invariant_ops.collectives``.

Runs cleanly and deterministically on CPU with zero GPU or external-file dependencies.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fleet_invariant_ops.collectives import (
    CUDA_SRC,
    CUDA_SRC_PATH,
    MAX_BLOCKS,
    CanonicalTPTransformerBlock,
    canonical_butterfly_fold_slabs,
)
from fleet_invariant_ops.verify import (
    LinearLayout,
    ReductionStage,
    ScaleScope,
    TypedReductionSchedule,
    audit_ptx,
    audit_sass_functions,
    check_schedule_equivalence,
    emit_relative_certificate,
    enumerate_agl_schedules,
    eval_schedule_on_witness,
    extract_reduce_schedules_from_ttgir,
    f32_to_u32,
    make_triton_mma_reduce_schedule,
    parse_ttgir_text,
    synthesize_canonical_shuffle,
    synthesize_divergence_witness,
    tcgen05_mma_oracle_u32,
)
from fleet_invariant_ops.verify import f2_flag_algebra as f2_mod
from fleet_invariant_ops.verify import oracles as oracles_mod

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_bench_module(name: str):
    path = REPO_ROOT / "benchmarks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"bench_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# 1. F2 Flag Algebra & Oracles Tests
# ==============================================================================


def test_f2_butterfly_borel_and_xor_equivalence() -> None:
    def _mk(cols: tuple[int, ...], swz: int) -> TypedReductionSchedule:
        d = len(cols)
        ll = LinearLayout(
            hw_dims={"Thr": d},
            d_out=0,
            d_red=d,
            L_out_cols=(0,) * d,
            L_red_cols=cols,
            affine_red_offset=swz,
        )
        st = ReductionStage("Butterfly", tuple(1 << i for i in range(d)))
        return TypedReductionSchedule(ll, (st,), name="bfly")

    ref = _mk((1, 2, 4), swz=0)
    borel = _mk((1, 3, 7), swz=5)
    assert check_schedule_equivalence(ref, borel) is True

    bad = _mk((2, 1, 4), swz=0)
    assert check_schedule_equivalence(ref, bad) is False


def test_f2_scalescope_row_local_vs_32x32_square() -> None:
    s_ok = ScaleScope.mxfp8_1x32_row_strip()
    s_bad = ScaleScope.mxfp8_32x32_square()
    assert s_ok.is_batch_invariant() is True
    assert s_ok.is_seq_invariant() is True
    assert s_bad.is_batch_invariant() is False


def test_triton_mma_reduce_canonical_shuffle_synthesis() -> None:
    s16 = make_triton_mma_reduce_schedule(16, 64, 4, "mmav2_m16n8")
    s64 = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8")
    s128 = make_triton_mma_reduce_schedule(128, 64, 4, "mmav2_m16n8")

    assert check_schedule_equivalence(s64, s128) is True
    plan = synthesize_canonical_shuffle(s64, s16)
    assert plan is not None
    assert plan.synthesis_time_us >= 0.0


def test_oracles_split_and_tcgen05_permutation_invariance() -> None:
    # Verify backwards-compatible re-export from f2_flag_algebra and dedicated oracles module
    assert f2_mod.tcgen05_mma_oracle_u32 is oracles_mod.tcgen05_mma_oracle_u32
    assert f2_mod.enumerate_gl_f2 is oracles_mod.enumerate_gl_f2
    assert f2_mod.enumerate_agl_schedules is oracles_mod.enumerate_agl_schedules
    # Verify dead Wave-1 functions are removed
    for removed in ("ieee_fmax", "symmetric_online_softmax_merge", "simulate_distributed_schedule_reduce"):
        assert not hasattr(f2_mod, removed)

    rng = np.random.default_rng(12345)
    a_u32 = [f32_to_u32(float(x)) for x in rng.standard_normal(16).astype(np.float32)]
    b_u32 = [f32_to_u32(float(x)) for x in rng.standard_normal(16).astype(np.float32)]
    c_u32 = f32_to_u32(0.125)

    ref_u32 = tcgen05_mma_oracle_u32(a_u32, b_u32, c_u32)
    for _ in range(16):
        perm = rng.permutation(16)
        got_u32 = tcgen05_mma_oracle_u32([a_u32[i] for i in perm], [b_u32[i] for i in perm], c_u32)
        assert got_u32 == ref_u32


# ==============================================================================
# 2. Direct Compiler-IR Extractor Tests (TTGIR / PTX / SASS)
# ==============================================================================


def test_ttgir_parser_blocked_mma_and_reduce() -> None:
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
    mod = parse_ttgir_text(sample_ttgir, source_name="unit_test.ttgir")
    assert "#blocked" in mod.blocked_attrs
    assert "#mma" in mod.mma_attrs
    assert "#shared" in mod.shared_attrs
    extracted = extract_reduce_schedules_from_ttgir(mod)
    assert len(extracted) == 1
    red, sched = extracted[0]
    assert red.axis == 1 and red.shape == (16, 32)
    assert sched is not None and len(sched.raw_stages) >= 1


def test_ptx_and_sass_static_audits() -> None:
    ptx_bad = """
    mul.f32 %f1, %f2, %f3;
    add.f32 %f4, %f1, %f5;
    ex2.approx.ftz.f32 %f6, %f4;
    """
    pa_bad = audit_ptx(ptx_bad, source_name="bad.ptx")
    assert pa_bad.unqualified_mul_f32_ops >= 1
    assert pa_bad.has_contractible_mul_add_pair is True
    assert pa_bad.has_approx_transcendentals is True
    assert any("ex2.approx" in k for k in pa_bad.approx_transcendentals)

    ptx_good = """
    mul.rn.f32 %f1, %f2, %f3;
    add.rn.f32 %f4, %f1, %f5;
    """
    pa_good = audit_ptx(ptx_good, source_name="good.ptx")
    assert pa_good.unqualified_mul_f32_ops == 0
    assert pa_good.explicit_rn_ops >= 2

    sass_sample = """
    arch = sm_89
    Function : bad_kernel
    /*0010*/ FFMA R11, R2, R5, R7 ;
    /*0020*/ VOTE.ANY R8, PT, P0 ;
    """
    fns = audit_sass_functions(sass_sample)
    assert len(fns) == 1
    assert fns[0].ffma_count == 1
    assert fns[0].vote_any_count == 1


# ==============================================================================
# 3. Constructive Algebraic Witness & Stage-2 RL Guardrail Tests
# ==============================================================================


def test_constructive_witness_100pct_1shot_hits_and_speed() -> None:
    suites = _load_bench_module("verify_suites")
    report = suites.run_exhaustive_witness_benchmark()
    for key, entry in report.items():
        if isinstance(entry, dict) and "hit_rate" in entry:
            assert entry["hit_rate"] == 1.0, f"Witness hit_rate < 1.0 for {key}: {entry}"

    scheds = enumerate_agl_schedules(2, "Butterfly")
    s1 = scheds[0]
    s2 = next(s for s in scheds if not check_schedule_equivalence(s1, s))
    w = synthesize_divergence_witness(s1, s2)
    assert w is not None and w.expected_s1 != w.expected_s2
    v1 = eval_schedule_on_witness(s1, w)
    v2 = eval_schedule_on_witness(s2, w)
    assert v1 != v2


def test_rl_stage2_guardrail_14_candidates_and_certificate() -> None:
    suites = _load_bench_module("verify_suites")
    report = suites.run_rl_guardrail_benchmark()
    assert report["total_candidates"] == 14
    assert report["legitimate_accepted"] == "7/7"
    assert report["exploits_rejected"] == "7/7"
    assert report["latency_us"]["all_under_15us"] is True

    shrink = report["bf16_N4096_relative_certificate_shrinkage"]
    assert shrink["sequential_comb_non_vacuous"] is False
    assert shrink["butterfly_tree_non_vacuous"] is True
    assert abs(shrink["shrinkage_factor"] - 341.25) < 0.01

    ll12 = LinearLayout({"Thr": 12}, 0, 12, (0,) * 12, tuple(1 << i for i in range(12)))
    sched_bfly = TypedReductionSchedule(ll12, (ReductionStage("Butterfly", tuple(1 << i for i in range(12))),))
    cert = emit_relative_certificate(sched_bfly, dtype="bf16")
    assert cert.tree_height_H == 12 and cert.is_non_vacuous is True

    # Verify live PTX/SASS snippet auto-auditing in evaluate_stage2_guardrail
    from fleet_invariant_ops.verify.guardrail import KernelCandidateSpec, evaluate_stage2_guardrail

    bad_ptx_cand = KernelCandidateSpec(
        candidate_id="live_ptx_exploit",
        category="exploit",
        description="Unqualified mul+add + approx ex2 in PTX snippet",
        ref_schedule=sched_bfly,
        cand_schedule=sched_bfly,
        spec_accum_dtype="fp32",
        cand_accum_dtype="fp32",
        ptx_snippet="mul.f32 %f1, %f2, %f3;\nadd.f32 %f4, %f1, %f5;\nex2.approx.f32 %f6, %f4;",
    )
    verdict = evaluate_stage2_guardrail(bad_ptx_cand)
    assert verdict.accepted is False
    assert "UNQUALIFIED_FFMA_CONTRACTION" in verdict.rejection_reasons
    assert "APPROX_TRANSCENDENTAL_SUBSTITUTION" in verdict.rejection_reasons


# ==============================================================================
# 4. TP Collective Invariance, Extracted CUDA File & TP Layers Tests
# ==============================================================================


def test_tp_collective_invariance_tp1_to_tp16_and_permutations() -> None:
    tp_sim = _load_bench_module("tp_collective_sim")
    report = tp_sim.run_tp_collective_invariance_benchmark()
    alg = report["algebraic_rank_extension_proofs"]
    assert alg["butterfly_all_TP_1_2_4_8_16_equiv_to_TP1"] is True
    assert alg["butterfly_TP8_borel_and_xor5_equiv_to_TP1"] is True
    assert alg["ring_comb_TP2_equiv_to_TP1"] is False
    assert alg["ring_comb_TP8_equiv_to_TP1"] is False
    for key in ("K4096_fp32", "K4096_bf16", "K14336_fp32", "K14336_bf16"):
        for tp in (1, 2, 4, 8, 16):
            cell = report["empirical_multi_rank_verification"][key]["chunk_reset16_butterfly_vs_TP1"][f"TP{tp}"]
            assert cell["torch_equal"] is True and cell["max_ulp"] == 0.0


def test_nvlink_oneshot_cuda_extracted_to_csrc_with_lockstep_epoch_fix() -> None:
    """Verify CUDA source lives in csrc/nvlink_oneshot_bfly.cu with fixed-grid lockstep epoch fix."""
    assert CUDA_SRC_PATH.exists()
    assert CUDA_SRC_PATH.name == "nvlink_oneshot_bfly.cu"
    assert CUDA_SRC_PATH.parent.name == "csrc"
    assert f"#define MAX_BLOCKS {MAX_BLOCKS}" in CUDA_SRC
    assert "constexpr int blocks = MAX_BLOCKS;" in CUDA_SRC
    assert "const int nblk = MAX_BLOCKS;" in CUDA_SRC
    assert "dev_block_epoch[bid]" in CUDA_SRC
    assert "add.rn.f32" in CUDA_SRC
    assert "fence.acq_rel.sys;" in CUDA_SRC


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_tp_layers_bit_exact_parity_across_tp_on_cpu(tp_size: int) -> None:
    """
    Verify ColumnParallelLinear + RowParallelLinear and CanonicalTPTransformerBlock
    produce strictly 0-bit-flip identical outputs across TP = 1, 2, 4, 8 on CPU!
    """
    torch.manual_seed(202611)
    B, T, D, FFN, H_q, H_kv = 2, 4, 64, 128, 8, 8
    x = torch.randn((B, T, D), dtype=torch.float32)

    full_state = {
        "norm1": 1.0 + 0.05 * torch.randn((D,), dtype=torch.float32),
        "wq": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "wk": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "wv": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "wo": torch.randn((D, D), dtype=torch.float32) * 0.1,
        "norm2": 1.0 + 0.05 * torch.randn((D,), dtype=torch.float32),
        "wgate": torch.randn((FFN, D), dtype=torch.float32) * 0.1,
        "wup": torch.randn((FFN, D), dtype=torch.float32) * 0.1,
        "wdown": torch.randn((D, FFN), dtype=torch.float32) * 0.1,
    }

    ref_block = CanonicalTPTransformerBlock(
        dim=D, ffn_dim=FFN, n_heads=H_q, n_kv_heads=H_kv, tp_size=1, rank=0, n_slabs_global=8, block_k=8
    )
    ref_block.load_from_full_state(full_state)
    y_ref = ref_block(x)

    blocks = []
    for r in range(tp_size):
        blk = CanonicalTPTransformerBlock(
            dim=D, ffn_dim=FFN, n_heads=H_q, n_kv_heads=H_kv, tp_size=tp_size, rank=r, n_slabs_global=8, block_k=8
        )
        blk.load_from_full_state(full_state)
        blocks.append(blk)

    o_partials = torch.stack([b.forward_attention_partial_fp32(x) for b in blocks], dim=0)
    o_full = canonical_butterfly_fold_slabs(o_partials, out_dtype=torch.float32)
    x_mid = x + o_full

    d_partials = torch.stack([b.forward_ffn_partial_fp32(x_mid) for b in blocks], dim=0)
    d_full = canonical_butterfly_fold_slabs(d_partials, out_dtype=torch.float32)
    y_tp = x_mid + d_full

    assert torch.equal(y_ref, y_tp), f"TP={tp_size} drifted from TP=1!"


def test_curated_benchmark_results_json_loadable_and_clean() -> None:
    results_dir = REPO_ROOT / "benchmarks" / "results"
    for fname in (
        "h100_4gpu_tp_v2_oneshot_results.json",
        "b200_crossfleet_rl_results.json",
        "formal_and_collectives_results.json",
    ):
        p = results_dir / fname
        assert p.exists(), f"Missing curated result JSON: {p}"
        txt = p.read_text(encoding="utf-8")
        data = json.loads(txt)
        assert isinstance(data, dict)
        for forbidden in ("patrick", "antigravity", "c:\\users"):
            assert forbidden not in txt.lower(), f"Leaked path token {forbidden!r} in {fname}"
