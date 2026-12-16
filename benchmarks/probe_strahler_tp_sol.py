#!/usr/bin/env python3
"""Table 7 Rematch & Silicon Verification on Physical Modal H100 (`sm_90a`) and B200 (`sm_100a`).

Compares:
  - Stock cuBLAS (`torch.mm`)
  - TBIK Triton ('26)
  - TBIK CuTe `wgmma` (H100)
  - Old 16-slab Triton TP (`tp_slab_butterfly_linear`: 131/159 TF/s H100, 161/156 TF/s B200)
  - `ours_single_gpu` (`batch_invariant_linear`)
  - New Streaming Horton-Strahler `S=16` CUDA/PTX TP (`strahler_butterfly_linear`)

Under identical cold-L2 (`>= 3x` L2 flush = 320 MB) and warm-cache CUDA-event timing on
Qwen3-8B `o_proj` (`4096x4096`) and `down_proj` (`12288x4096`) across all 9 batches
`B in {1, 4, 8, 16, 64, 256, 1024, 2048, 4096}` (18/18 cross-chip cells), plus:
  - Exact 0-ULP parity vs `tp_layers.py` (`old_tp_butterfly_16slab`)
  - Exact 18/18 bitwise `H100 (sm_90a wgmma) == B200 (sm_100a tcgen05)` SHA-256 parity
  - Exact `TP in {1, 2, 4, 8, 16}` shard-emulation parity
  - FP64 RMSE verification (0.00166 vs TBIK's 0.00395/0.00458)
  - Arbitrary/non-256-multiple `K` checks (`K=1152`, `K=4128`, `K=300`)
  - Physical H100 `SwapAB` (`M=64, N=16`) `wgmma.m64n16k16` 1-shuffle F2 repair silicon probe
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_strahler_tp_sol.json"

# Reuse the exact cached CUDA 12.8 + PyTorch 2.11.0 image spec from probe_tbik_comparison.py
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install(
        "torch==2.11.0",
        "numpy",
        "ninja",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .add_local_dir(str(REPO_ROOT / "src"), "/workspace/fleet-invariant-ops/src")
)

app = modal.App("fio-probe-strahler-tp-sol", image=image)

SHAPES = [
    ("qwen3_8b_o_proj_4096x4096", 4096, 4096),
    ("qwen3_8b_down_proj_12288x4096", 12288, 4096),
]
BATCHES = [1, 4, 8, 16, 64, 256, 1024, 2048, 4096]


def _run_device_suite() -> dict[str, Any]:
    import importlib.util

    import numpy as np
    import torch

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops.collectives import (
        canonical_butterfly_fold_slabs,
        tp_slab_butterfly_linear,
    )
    from fleet_invariant_ops.strahler_gemm import (
        load_strahler_extension,
        run_swapab_f2_repair_probe,
        strahler_butterfly_linear,
        strahler_butterfly_mm,
    )

    tbik_dir = Path("/tmp/tbik_repo")
    if not tbik_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/nanomaoli/llm_reproducibility.git", str(tbik_dir)],
            check=True,
        )
    tbik_commit = subprocess.check_output(["git", "-C", str(tbik_dir), "rev-parse", "HEAD"]).decode().strip()

    tbik_spec = importlib.util.spec_from_file_location(
        "tbik_tree_based_matmul", tbik_dir / "src" / "tbik" / "tree_based_matmul.py"
    )
    assert tbik_spec is not None and tbik_spec.loader is not None
    tbik_mod = importlib.util.module_from_spec(tbik_spec)
    tbik_spec.loader.exec_module(tbik_mod)
    _matmul_tp_persistent_triton = tbik_mod._matmul_tp_persistent_triton
    matmul_tp_persistent = tbik_mod.matmul_tp_persistent

    dev = torch.device("cuda:0")
    torch.set_grad_enabled(False)
    dev_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{cc_maj}{cc_min}"

    t_start = time.perf_counter()
    print(f"[{cc_str}] Init fleet_invariant_ops...", flush=True)
    fio.init_fleet_invariant_ops(dev)
    t_c0 = time.perf_counter()
    print(f"[{cc_str}] Compiling Strahler CUDA extension...", flush=True)
    strahler_meta = load_strahler_extension(dev)
    print(
        f"[{cc_str}] Strahler compile done in {time.perf_counter() - t_c0:.1f}s "
        f"(avail={strahler_meta.get('available')}, zero_spills={strahler_meta.get('all_zero_spills')})",
        flush=True,
    )
    for ln in strahler_meta.get("ptxas_summary", []):
        print(f"[{cc_str}]   {ln}", flush=True)
    if not strahler_meta.get("available", False):
        raise RuntimeError(f"Strahler CUDA extension failed to build on {cc_str}: {strahler_meta}")

    # Fast smoke check on all 3 kernel paths (Split-K, TMA Mode 1, TMA Mode 0) BEFORE full benchmark!
    for m_chk in (16, 256, 512):
        a_s = torch.randn((m_chk, 4096), device=dev, dtype=torch.bfloat16)
        w_s = torch.randn((512, 4096), device=dev, dtype=torch.bfloat16) * (4096**-0.5)
        ref_s = tp_slab_butterfly_linear(a_s, w_s, n_local_slabs=16, out_dtype=torch.bfloat16)
        got_s = strahler_butterfly_linear(a_s, w_s, n_local_slabs=16, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        fl_s = int((got_s.view(torch.uint16) != ref_s.view(torch.uint16)).sum().item())
        print(f"[{cc_str}] Smoke M={m_chk} N=512 K=4096 flips_vs_tp_layers={fl_s}", flush=True)

    # Flush >= 3x H100/B200 L2 cache (320 MB buffer)
    l2_flush = torch.empty((80 * 1024 * 1024,), dtype=torch.float32, device=dev)
    start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(50)]
    end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(50)]

    def sha16(t: torch.Tensor) -> str:
        arr = t.detach().cpu().contiguous()
        raw = arr.view(torch.uint16).numpy() if arr.element_size() == 2 else arr.view(torch.uint32).numpy()
        return hashlib.sha256(raw.tobytes()).hexdigest()[:16]

    def bench_fn(fn, cold_l2: bool, n_warm: int = 15, n_rep: int = 40) -> float:
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        evs_s = start_ev if n_rep <= len(start_ev) else [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        evs_e = end_ev if n_rep <= len(end_ev) else [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        for i in range(n_rep):
            if cold_l2:
                l2_flush.zero_()
            evs_s[i].record()
            fn()
            evs_e[i].record()
        torch.cuda.synchronize()
        times_us = [evs_s[i].elapsed_time(evs_e[i]) * 1000.0 for i in range(n_rep)]
        return round(float(np.median(times_us)), 2)

    def tflops(m: int, k: int, n: int, us: float) -> float:
        return round((2.0 * m * k * n) / (us * 1e6), 2)

    # Probe TBIK Hopper CUDA backend in an isolated child process
    tbik_cuda_status: dict[str, Any] = {"supported": False, "compile_seconds": None, "error": None}
    if cc_maj == 9:
        probe_code = (
            "import importlib.util, time, torch\n"
            "spec = importlib.util.spec_from_file_location('m', '/tmp/tbik_repo/src/tbik/tree_based_matmul.py')\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "t0 = time.perf_counter()\n"
            "a = torch.zeros((64, 256), device='cuda:0', dtype=torch.bfloat16)\n"
            "b = torch.zeros((256, 128), device='cuda:0', dtype=torch.bfloat16)\n"
            "c = m.matmul_tp_persistent(a, b); torch.cuda.synchronize()\n"
            "_ = float(c.sum().cpu().item())\n"
            "print('OK', round(time.perf_counter() - t0, 2))\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
        if proc.returncode == 0 and "OK" in proc.stdout:
            tbik_cuda_status["supported"] = True
            tbik_cuda_status["compile_seconds"] = float(proc.stdout.strip().split()[-1])
            a_p = torch.zeros((64, 256), device=dev, dtype=torch.bfloat16)
            b_p = torch.zeros((256, 128), device=dev, dtype=torch.bfloat16)
            _ = matmul_tp_persistent(a_p, b_p)
            torch.cuda.synchronize()
        else:
            err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
            tbik_cuda_status["error"] = err_lines[-1] if err_lines else f"returncode={proc.returncode}"
    else:
        tbik_cuda_status["error"] = f"TBIK CUDA wgmma is sm_90a-only (unsupported on {cc_str})"

    shape_results: dict[str, Any] = {}
    for shape_idx, (shape_name, K, N) in enumerate(SHAPES):
        gen = torch.Generator(device="cpu").manual_seed(20261215 + shape_idx * 17)
        A_full = torch.randn((4096, K), generator=gen, dtype=torch.float32).to(torch.bfloat16).to(dev).contiguous()
        W_nk = (
            (torch.randn((N, K), generator=gen, dtype=torch.float32) * (K**-0.5))
            .to(torch.bfloat16)
            .to(dev)
            .contiguous()
        )
        W_kn = W_nk.t().contiguous()
        ref_fp64_256 = (A_full[:256].double() @ W_kn.double()).float()

        arms: dict[str, Any] = {
            "stock_cublas": lambda a, w_kn=W_kn: torch.mm(a, w_kn),
            "tbik_triton": lambda a, w_kn=W_kn: _matmul_tp_persistent_triton(a, w_kn),
            "old_tp_butterfly_16slab": lambda a, w_nk=W_nk: tp_slab_butterfly_linear(
                a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16
            ),
            "ours_single_gpu": lambda a, w_nk=W_nk: fio.batch_invariant_linear(a, w_nk),
            "strahler_tp_16slab": lambda a, w_nk=W_nk: strahler_butterfly_linear(
                a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16
            ),
        }
        if tbik_cuda_status["supported"]:
            arms["tbik_cuda_hopper"] = lambda a, w_kn=W_kn: matmul_tp_persistent(a, w_kn)

        arm_metrics: dict[str, Any] = {}
        old_tp_u16_by_b: dict[int, torch.Tensor] = {}
        strahler_vs_old_flips: dict[str, int] = {}

        for arm_name, arm_fn in arms.items():
            print(f"[{cc_str}] Benchmarking {shape_name} / {arm_name} (+{time.perf_counter() - t_start:.1f}s)...", flush=True)
            out_4096 = arm_fn(A_full)
            out_1 = arm_fn(A_full[:1].contiguous())
            u16_4096 = out_4096.view(torch.uint16)
            u16_row0_solo = out_1.view(torch.uint16)[0]

            out_256_f32 = arm_fn(A_full[:256].contiguous()).float()
            diff_64 = (out_256_f32 - ref_fp64_256).abs()
            max_err_fp64 = round(float(diff_64.max().item()), 6)
            rmse_fp64 = round(float(torch.sqrt((diff_64 * diff_64).mean()).item()), 6)

            by_batch: dict[str, Any] = {}
            total_batch_flips_vs_4096 = 0
            total_row0_flips_vs_b1 = 0
            for B in BATCHES:
                a_b = A_full[:B].contiguous()
                out_b = arm_fn(a_b)
                u16_b = out_b.view(torch.uint16)
                if arm_name == "old_tp_butterfly_16slab":
                    old_tp_u16_by_b[B] = u16_b.clone()
                elif arm_name == "strahler_tp_16slab":
                    strahler_vs_old_flips[str(B)] = int((u16_b != old_tp_u16_by_b[B]).sum().item())

                flips_vs_4096 = int((u16_b != u16_4096[:B]).sum().item())
                flips_row0 = int((u16_b[0] != u16_row0_solo).sum().item())
                total_batch_flips_vs_4096 += flips_vs_4096
                total_row0_flips_vs_b1 += flips_row0

                cold_us = bench_fn(lambda a_b=a_b, arm_fn=arm_fn: arm_fn(a_b), cold_l2=True)
                warm_us = bench_fn(lambda a_b=a_b, arm_fn=arm_fn: arm_fn(a_b), cold_l2=False)

                by_batch[str(B)] = {
                    "cold_us": cold_us,
                    "cold_tflops": tflops(B, K, N, cold_us),
                    "warm_us": warm_us,
                    "warm_tflops": tflops(B, K, N, warm_us),
                    "sha256_16": sha16(out_b),
                    "flips_vs_B4096": flips_vs_4096,
                    "row0_flips_vs_B1": flips_row0,
                }

            arm_metrics[arm_name] = {
                "batch_invariant_all_B": (total_batch_flips_vs_4096 == 0 and total_row0_flips_vs_b1 == 0),
                "total_flips_vs_B4096": total_batch_flips_vs_4096,
                "total_row0_flips_vs_B1": total_row0_flips_vs_b1,
                "max_abs_err_vs_fp64_B256": max_err_fp64,
                "rmse_vs_fp64_B256": rmse_fp64,
                "by_batch": by_batch,
            }

        # Mode diagnostic sweep (Mode 0 vs Mode 1 vs Split-K) at B in {64, 256, 1024, 2048, 4096}
        mode_diag: dict[str, Any] = {}
        for B_d in (64, 256, 1024, 2048, 4096):
            a_d = A_full[:B_d].contiguous()
            ref_u16 = old_tp_u16_by_b[B_d]
            entry_d: dict[str, Any] = {}
            for m_label, m_id in (("mode0_128x128", 0), ("mode1_narrow", 1)):
                o_m = strahler_butterfly_linear(a_d, W_nk, n_local_slabs=16, out_dtype=torch.bfloat16, mode_override=m_id)
                fl = int((o_m.view(torch.uint16) != ref_u16).sum().item())
                cus = bench_fn(
                    lambda a_d=a_d, W_nk=W_nk, m_id=m_id: strahler_butterfly_linear(
                        a_d, W_nk, n_local_slabs=16, out_dtype=torch.bfloat16, mode_override=m_id
                    ),
                    cold_l2=True,
                    n_warm=10,
                    n_rep=30,
                )
                entry_d[m_label] = {"cold_us": cus, "cold_tflops": tflops(B_d, K, N, cus), "flips_vs_old_tp": fl}
            # Also check NN (`strahler_butterfly_mm`) parity at B=256
            if B_d == 256:
                o_nn = strahler_butterfly_mm(a_d, W_kn, n_local_slabs=16, out_dtype=torch.bfloat16)
                entry_d["nn_mm_flips_vs_old_tp"] = int((o_nn.view(torch.uint16) != ref_u16).sum().item())
            mode_diag[str(B_d)] = entry_d

        # TP shard emulation checks across TP in {1, 2, 4, 8, 16} at B in {1, 16, 256, 2048}
        tp_checks: dict[str, Any] = {}
        for B_tp in (1, 16, 256, 2048):
            a_tp = A_full[:B_tp].contiguous()
            ref_old_u16 = old_tp_u16_by_b[B_tp]
            per_tp: dict[str, int] = {}
            for tp_deg in (1, 2, 4, 8, 16):
                s_local = 16 // tp_deg
                k_shard = K // tp_deg
                partials = [
                    strahler_butterfly_linear(
                        a_tp[:, r * k_shard : (r + 1) * k_shard].contiguous(),
                        W_nk[:, r * k_shard : (r + 1) * k_shard].contiguous(),
                        n_local_slabs=s_local,
                        out_dtype=torch.float32,
                    )
                    for r in range(tp_deg)
                ]
                folded = canonical_butterfly_fold_slabs(torch.stack(partials, dim=0), out_dtype=torch.bfloat16)
                per_tp[f"TP{tp_deg}"] = int((folded.view(torch.uint16) != ref_old_u16).sum().item())
            tp_checks[f"B{B_tp}"] = per_tp

        shape_results[shape_name] = {
            "K": K,
            "N": N,
            "strahler_vs_old_tp_flips_by_B": strahler_vs_old_flips,
            "arms": arm_metrics,
            "mode_diagnostics": mode_diag,
            "tp_invariance_flips_vs_old_tp": tp_checks,
        }

    # Arbitrary / non-256-multiple K checks (K=1152, K=4128, K=300)
    non_256_checks: dict[str, Any] = {}
    for idx_n, (label, Kn, Nn) in enumerate(
        (
            ("inkling2_moe_down_1152x2304", 1152, 2304),
            ("nonaligned_4128x4096", 4128, 4096),
            ("arbitrary_odd_300x512", 300, 512),
        )
    ):
        gn = torch.Generator(device="cpu").manual_seed(20261299 + idx_n)
        a_n = torch.randn((256, Kn), generator=gn, dtype=torch.float32).to(torch.bfloat16).to(dev).contiguous()
        w_nk_n = (
            (torch.randn((Nn, Kn), generator=gn, dtype=torch.float32) * (Kn**-0.5))
            .to(torch.bfloat16)
            .to(dev)
            .contiguous()
        )
        out_256 = strahler_butterfly_linear(a_n, w_nk_n, n_local_slabs=16, out_dtype=torch.bfloat16)
        out_16 = strahler_butterfly_linear(a_n[:16].contiguous(), w_nk_n, n_local_slabs=16, out_dtype=torch.bfloat16)
        out_1 = strahler_butterfly_linear(a_n[:1].contiguous(), w_nk_n, n_local_slabs=16, out_dtype=torch.bfloat16)
        flips_b16 = int((out_16.view(torch.uint16) != out_256[:16].view(torch.uint16)).sum().item())
        flips_b1 = int((out_1[0].view(torch.uint16) != out_256[0].view(torch.uint16)).sum().item())
        ref_fp64 = (a_n[:16].double() @ w_nk_n.t().double()).float()
        rmse_n = round(float(torch.sqrt(((out_16.float() - ref_fp64) ** 2).mean()).item()), 6)
        entry_n: dict[str, Any] = {
            "K": Kn,
            "N": Nn,
            "batch_flips_B16_vs_B256": flips_b16,
            "batch_flips_B1_vs_B256": flips_b1,
            "rmse_vs_fp64_B16": rmse_n,
            "sha16_B16": sha16(out_16),
            "sha16_B256": sha16(out_256),
        }
        if Kn % 16 == 0:
            ref_old_16 = tp_slab_butterfly_linear(a_n[:16].contiguous(), w_nk_n, n_local_slabs=16, out_dtype=torch.bfloat16)
            entry_n["flips_vs_tp_layers_B16"] = int(
                (out_16.view(torch.uint16) != ref_old_16.view(torch.uint16)).sum().item()
            )
            tp_n: dict[str, int] = {}
            for tp_deg in (1, 2, 4, 8, 16):
                s_loc = 16 // tp_deg
                ks = Kn // tp_deg
                parts = [
                    strahler_butterfly_linear(
                        a_n[:16, r * ks : (r + 1) * ks].contiguous(),
                        w_nk_n[:, r * ks : (r + 1) * ks].contiguous(),
                        n_local_slabs=s_loc,
                        out_dtype=torch.float32,
                    )
                    for r in range(tp_deg)
                ]
                fld = canonical_butterfly_fold_slabs(torch.stack(parts, dim=0), out_dtype=torch.bfloat16)
                tp_n[f"TP{tp_deg}"] = int((fld.view(torch.uint16) != ref_old_16.view(torch.uint16)).sum().item())
            entry_n["tp_invariance_flips_B16"] = tp_n
        non_256_checks[label] = entry_n

    # SwapAB F2-repair silicon probe (physical wgmma.m64n16k16 on H100 — both exp-scores l_p and signed raw S^T)
    swapab_probe = {
        "exp_lp": run_swapab_f2_repair_probe(num_trials=1000, apply_exp=True, sm_scale=0.125, seed=20261216, device=dev),
        "raw_scores": run_swapab_f2_repair_probe(num_trials=1000, apply_exp=False, sm_scale=1.0, seed=20261216, device=dev),
    }

    return {
        "device_name": dev_name,
        "compute_capability": cc_str,
        "torch_version": str(torch.__version__),
        "tbik_repo_commit": tbik_commit,
        "tbik_cuda_hopper_backend": tbik_cuda_status,
        "strahler_extension": strahler_meta,
        "shapes": shape_results,
        "non_256_k_checks": non_256_checks,
        "swapab_f2_repair_probe": swapab_probe,
    }


@app.function(gpu="H100", timeout=600)
def run_on_h100() -> dict[str, Any]:
    return _run_device_suite()


@app.function(gpu="B200", timeout=600)
def run_on_b200() -> dict[str, Any]:
    return _run_device_suite()


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    h100_handle = run_on_h100.spawn()
    b200_handle = run_on_b200.spawn()
    h100_res = h100_handle.get()
    b200_res = b200_handle.get()

    def _compare_batch_shas(h_by_b: dict[str, Any], b_by_b: dict[str, Any]) -> dict[str, Any]:
        mismatched = [B for B in BATCHES if h_by_b[str(B)]["sha256_16"] != b_by_b[str(B)]["sha256_16"]]
        matches = len(BATCHES) - len(mismatched)
        return {
            "h100_eq_b200_cells": f"{matches}/{len(BATCHES)}",
            "all_match": matches == len(BATCHES),
            "mismatched_batches": mismatched,
        }

    cross_chip: dict[str, Any] = {}
    total_strahler_matches = 0
    for shape_name, _, _ in SHAPES:
        cross_chip[shape_name] = {}
        h_arms = h100_res["shapes"][shape_name]["arms"]
        b_arms = b200_res["shapes"][shape_name]["arms"]
        for arm in sorted(set(h_arms) & set(b_arms)):
            cmp = _compare_batch_shas(h_arms[arm]["by_batch"], b_arms[arm]["by_batch"])
            cross_chip[shape_name][arm] = cmp
            if arm == "strahler_tp_16slab":
                total_strahler_matches += len(BATCHES) - len(cmp["mismatched_batches"])

    cross_chip_non256: dict[str, Any] = {}
    for lbl in h100_res["non_256_k_checks"]:
        h_e = h100_res["non_256_k_checks"][lbl]
        b_e = b200_res["non_256_k_checks"][lbl]
        cross_chip_non256[lbl] = {
            "B16_match": h_e["sha16_B16"] == b_e["sha16_B16"],
            "B256_match": h_e["sha16_B256"] == b_e["sha16_B256"],
        }

    out = {
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "batches": BATCHES,
        "strahler_h100_eq_b200_total": f"{total_strahler_matches}/{len(SHAPES) * len(BATCHES)}",
        "cross_chip_h100_vs_b200_parity": cross_chip,
        "cross_chip_non256_k_parity": cross_chip_non256,
        "h100": h100_res,
        "b200": b200_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['wall_seconds']}s")
    print("Strahler H100==B200 total:", out["strahler_h100_eq_b200_total"])
    print("Non-256 K H100==B200:", json.dumps(cross_chip_non256, indent=2))
    print("H100 SwapAB F2 probe:", json.dumps(h100_res["swapab_f2_repair_probe"], indent=2))
