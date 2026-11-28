"""
TP-Invariance, Cross-Fleet RL Rollout Parity & Static Verifier Benchmark CLI
============================================================================

Modes:
  - ``--mode summary``: Prints the curated hardware measurements from
    ``benchmarks/results/`` (4x NVLink ``TP=1..4`` One-Shot IPC,
    heterogeneous ``H100 TP=2 decode == B200 TP=1 prefill`` RL importance
    sampling, and static F2 verifier / witness / guardrail results).
  - ``--mode cpu-sim``: Runs live local CPU verification of:
      1. ``benchmarks/verify_suites.py`` (100% 1-shot witness hit rate + 14/14 guardrail)
      2. ``benchmarks/tp_collective_sim.py`` (``TP = 1, 2, 4, 8, 16`` 0-ULP shard parity
         + Borel/XOR rank permutation invariance)
  - ``--mode multi-gpu-tp``: Runs live ``torch.distributed`` NCCL/NVLink
    canonical butterfly AllReduce parity check (launch via ``torchrun``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import torch.distributed as dist

from fleet_invariant_ops.collectives import canonical_nvlink_butterfly_allreduce_fp32

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def _load_sibling_module(name: str):
    path = BENCH_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_summary() -> None:
    h100_path = RESULTS_DIR / "h100_4gpu_tp_v2_oneshot_results.json"
    b200_path = RESULTS_DIR / "b200_crossfleet_rl_results.json"
    fc_path = RESULTS_DIR / "formal_and_collectives_results.json"

    print("=== Curated Hardware & Formal Verification Summary ===")
    if h100_path.exists():
        h = json.loads(h100_path.read_text(encoding="utf-8"))
        mat = h.get("cross_tp_x_batch_matrix", {})
        b200_chk = h.get("b200_crossfleet_sha256_check", {})
        print(f"[4x NVLink TP=1..4 One-Shot IPC] GPUs={h.get('gpu_name')} x{h.get('num_gpus')}")
        for stack, info in mat.items():
            cells = info.get("cells", {})
            n_ok = sum(1 for c in cells.values() if c.get("exact_bitwise_equal"))
            print(
                f"  stack={stack:10s} identical_cells={n_ok}/{len(cells)} "
                f"max_is_err={info.get('max_is_ratio_err_across_all_TPxB')} "
                f"ref_sha256={str(info.get('ref_TP1_B1_fp32_sha256', ''))[:16]}"
            )
        print(
            f"  B200 cross-fleet SHA-256 exact match: "
            f"chosen={b200_chk.get('chosen_sha256_exact_match')} "
            f"full_fp32={b200_chk.get('full_fp32_sha256_exact_match')} "
            f"full_bf16={b200_chk.get('full_bf16_sha256_exact_match')}"
        )
    if b200_path.exists():
        b = json.loads(b200_path.read_text(encoding="utf-8"))
        comps = b.get("comparisons", {})
        print(f"[Heterogeneous H100 TP=2 Decode == B200 TP=1 Prefill] GPU={b.get('b200_gpu_name')}")
        for stack in ("ours", "stock"):
            if stack in comps:
                tok = comps[stack].get("trajectory_tokens_256", {})
                fv = comps[stack].get("full_vocab_8M", {})
                print(
                    f"  stack={stack:6s} chosen_flips={tok.get('chosen_fp32_bit_mismatches')}/{tok.get('num_tokens')} "
                    f"max_IS_err={tok.get('max_abs_is_ratio_err')} "
                    f"argmax_flips={tok.get('argmax_token_mismatches_of_256')}/{tok.get('num_tokens')} "
                    f"vocab8M_fp32_flips={fv.get('fp32_bit_mismatches')}/{fv.get('total_elements')}"
                )
    if fc_path.exists():
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        g = fc.get("part_3_rl_kernel_guardrail", {})
        lat = g.get("latency_us", {})
        cert = g.get("bf16_N4096_relative_certificate_shrinkage", {})
        print(
            f"[Static Verifier & RL Guardrail] legit={g.get('legitimate_accepted')} "
            f"exploits_rejected={g.get('exploits_rejected')} "
            f"median_us={lat.get('median_across_14_candidates_us')} "
            f"bf16_N4096_shrinkage={cert.get('shrinkage_factor')}x"
        )


def _run_cpu_sim() -> None:
    print("Running live CPU verification (witness + RL guardrail + TP=1..16 collectives)...")
    verify_suites = _load_sibling_module("verify_suites")
    tp_sim = _load_sibling_module("tp_collective_sim")
    w = verify_suites.run_exhaustive_witness_benchmark()
    g = verify_suites.run_rl_guardrail_benchmark()
    c = tp_sim.run_tp_collective_invariance_benchmark()
    print(
        json.dumps(
            {
                "witness_summary": w.get("timing_us", w),
                "rl_guardrail_summary": {k: v for k, v in g.items() if k != "verdicts"},
                "tp_algebraic_proofs": c["algebraic_rank_extension_proofs"],
            },
            indent=2,
        )
    )


def _run_multi_gpu_tp() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("--mode multi-gpu-tp requires CUDA GPUs and torchrun")
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)

    g = torch.Generator(device="cpu").manual_seed(2026)
    partials_cpu = [torch.randn((256, 4096), generator=g, dtype=torch.float32) for _ in range(world)]
    local_p = partials_cpu[rank].to(f"cuda:{rank}")

    res_rd = canonical_nvlink_butterfly_allreduce_fp32(local_p, algo="recursive_doubling")
    res_rab = canonical_nvlink_butterfly_allreduce_fp32(local_p, algo="rabenseifner")
    res_ag = canonical_nvlink_butterfly_allreduce_fp32(local_p, algo="allgather_bfly")

    assert torch.equal(res_rd, res_rab), "recursive_doubling vs rabenseifner bit mismatch!"
    assert torch.equal(res_rd, res_ag), "recursive_doubling vs allgather_bfly bit mismatch!"
    if rank == 0:
        digest = hashlib.sha256(res_rd.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
        print(f"TP={world} canonical butterfly AllReduce parity PASS (0 bit flips across RD/Rab/AG), sha256={digest}")
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="fleet-invariant-ops TP & cross-fleet verifier benchmarks")
    parser.add_argument(
        "--mode",
        choices=("summary", "cpu-sim", "multi-gpu-tp"),
        default="summary",
        help="Execution mode (default: summary)",
    )
    args = parser.parse_args()
    if args.mode == "summary":
        _run_summary()
    elif args.mode == "cpu-sim":
        _run_cpu_sim()
    else:
        _run_multi_gpu_tp()


if __name__ == "__main__":
    main()
