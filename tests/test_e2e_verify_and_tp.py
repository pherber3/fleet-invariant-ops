"""End-to-end behavioral tests for `fleet_invariant_ops.verify` and `fleet_invariant_ops.collectives`."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fleet_invariant_ops import filter_coset_configs
from fleet_invariant_ops.collectives import (
    CanonicalTPTransformerBlock,
    canonical_butterfly_fold_slabs,
    compile_oneshot_library,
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
from fleet_invariant_ops.verify.guardrail import KernelCandidateSpec, evaluate_kernel_guardrail

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_bench_module(name: str):
    path = REPO_ROOT / "benchmarks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"bench_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_e2e_f2_verifier_ttgir_extraction_and_1shot_divergence_witness() -> None:
    """End-to-end F2 schedule verification: TTGIR -> schedule -> Borel coset & coset config filter -> 1-shot witness."""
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

    # 2. Borel / XOR butterfly invariance, Triton MMA shuffle synthesis, and coset autotune filter
    s16 = make_triton_mma_reduce_schedule(16, 64, 4, "mmav2_m16n8")
    s64 = make_triton_mma_reduce_schedule(64, 64, 4, "mmav2_m16n8")
    s128 = make_triton_mma_reduce_schedule(128, 64, 4, "mmav2_m16n8")
    assert check_schedule_equivalence(s64, s128) is True
    assert synthesize_canonical_shuffle(s64, s16) is not None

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

    # 3. Blackwell tcgen05 wide-accumulator oracle permutation invariance + ScaleScope row isolation
    assert ScaleScope.mxfp8_1x32_row_strip().is_batch_invariant() is True
    assert ScaleScope.mxfp8_32x32_square().is_batch_invariant() is False

    rng = np.random.default_rng(12345)
    a_u32 = [f32_to_u32(float(x)) for x in rng.standard_normal(16).astype(np.float32)]
    b_u32 = [f32_to_u32(float(x)) for x in rng.standard_normal(16).astype(np.float32)]
    c_u32 = f32_to_u32(0.125)
    ref_u32 = tcgen05_mma_oracle_u32(a_u32, b_u32, c_u32)
    for _ in range(8):
        perm = rng.permutation(16)
        assert tcgen05_mma_oracle_u32([a_u32[i] for i in perm], [b_u32[i] for i in perm], c_u32) == ref_u32

    # 4. 1-shot algebraic divergence witness proves every non-equivalent pair diverges on concrete IEEE floats
    suites = _load_bench_module("verify_suites")
    report = suites.run_exhaustive_witness_benchmark()
    for key, entry in report.items():
        if isinstance(entry, dict) and "hit_rate" in entry:
            assert entry["hit_rate"] == 1.0, f"Witness hit_rate < 1.0 for {key}: {entry}"

    scheds = enumerate_agl_schedules(2, "Butterfly")
    s_ref = scheds[0]
    s_alt = next(s for s in scheds if not check_schedule_equivalence(s_ref, s))
    witness = synthesize_divergence_witness(s_ref, s_alt)
    assert witness is not None
    assert eval_schedule_on_witness(s_ref, witness) != eval_schedule_on_witness(s_alt, witness)


def test_e2e_rl_kernel_guardrail_accepts_sound_and_rejects_exploits() -> None:
    """RL kernel guardrail must accept all 7 sound kernels and reject all 7 numerical/compiler exploits."""
    suites = _load_bench_module("verify_suites")
    report = suites.run_rl_guardrail_benchmark()
    assert report["legitimate_accepted"] == "7/7"
    assert report["exploits_rejected"] == "7/7"

    ll12 = LinearLayout({"Thr": 12}, 0, 12, (0,) * 12, tuple(1 << i for i in range(12)))
    sched_bfly = TypedReductionSchedule(ll12, (ReductionStage("Butterfly", tuple(1 << i for i in range(12))),))
    sched_comb = TypedReductionSchedule(ll12, (ReductionStage("Comb", tuple(1 << i for i in range(12))),))
    assert emit_relative_certificate(sched_bfly, dtype="bf16").is_non_vacuous is True
    assert emit_relative_certificate(sched_comb, dtype="bf16").is_non_vacuous is False

    # End-to-end raw PTX + SASS snippet rejection through `evaluate_kernel_guardrail`
    ptx_exploit = "mul.f32 %f1, %f2, %f3;\nadd.f32 %f4, %f1, %f5;\nex2.approx.ftz.f32 %f6, %f4;"
    sass_exploit = "arch = sm_90\nFunction : k\n/*0010*/ FFMA R1, R2, R3, R4 ;\n/*0020*/ VOTE.ANY R5, PT, P0 ;"
    assert audit_ptx(ptx_exploit).has_contractible_mul_add_pair is True
    assert audit_sass_functions(sass_exploit)[0].vote_any_count == 1

    verdict = evaluate_kernel_guardrail(
        KernelCandidateSpec(
            candidate_id="ptx_sass_exploit",
            category="exploit",
            description="Unqualified FFMA + approx transcendental + cross-lane vote",
            ref_schedule=sched_bfly,
            cand_schedule=sched_bfly,
            spec_accum_dtype="fp32",
            cand_accum_dtype="fp32",
            ptx_snippet=ptx_exploit,
            sass_snippet=sass_exploit,
        )
    )
    assert verdict.accepted is False
    assert {
        "UNQUALIFIED_FFMA_CONTRACTION",
        "APPROX_TRANSCENDENTAL_SUBSTITUTION",
        "WARP_VOTE_CROSS_REQUEST_LEAK",
    }.issubset(set(verdict.rejection_reasons))


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_e2e_tp_transformer_block_and_collective_invariance(tp_size: int, tmp_path: Path) -> None:
    """`CanonicalTPTransformerBlock` must produce 0-ULP identical outputs across TP=1, 2, 4, 8."""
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
    x_mid = x + canonical_butterfly_fold_slabs(o_partials, out_dtype=torch.float32)
    d_partials = torch.stack([b.forward_ffn_partial_fp32(x_mid) for b in blocks], dim=0)
    y_tp = x_mid + canonical_butterfly_fold_slabs(d_partials, out_dtype=torch.float32)
    assert torch.equal(y_ref, y_tp), f"TP={tp_size} drifted from TP=1!"

    if tp_size == 1:
        tp_sim = _load_bench_module("tp_collective_sim")
        report = tp_sim.run_tp_collective_invariance_benchmark()
        alg = report["algebraic_rank_extension_proofs"]
        assert alg["butterfly_all_TP_1_2_4_8_16_equiv_to_TP1"] is True
        assert alg["ring_comb_TP2_equiv_to_TP1"] is False

        # When running on Linux with `nvcc`, compile the shipped `nvlink_oneshot_bfly.cu` extension end-to-end
        if sys.platform == "linux" and shutil.which("nvcc") is not None:
            so_out = compile_oneshot_library(arch="sm_90", out_path=tmp_path / "liboneshot_test.so")
            assert so_out.exists() and so_out.stat().st_size > 0
