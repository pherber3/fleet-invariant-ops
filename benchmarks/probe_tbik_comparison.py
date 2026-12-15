#!/usr/bin/env python3
"""Head-to-head H100 & B200 benchmark comparing TBIK (ICML 2026 Triton + post-paper
warp-specialized Hopper CUDA `wgmma` backend), Thinking Machines Lab `batch_invariant_ops`
(fixed tiles), Stock PyTorch/cuBLAS, and `fleet_invariant_ops` (both TP-invariant
16-slab FP32 butterfly and single-GPU fleet-invariant GEMM).

Evaluates Qwen3-8B row-parallel projections (`o_proj`: K=4096, N=4096; `down_proj`:
K=12288, N=4096) across decode and prefill batch sizes B in {1, 4, 8, 16, 64, 256,
1024, 2048, 4096} under identical cold-L2 (>= 3x L2 flush) and warm-cache CUDA-event
timing on NVIDIA H100 (`sm_90`) and NVIDIA B200 (`sm_100a`), plus:
  - Bitwise batch invariance (B vs. B=4096[:B] and B=1 row 0)
  - Bitwise TP invariance across TP in {1, 2, 4, 8}
  - Cross-chip H100 = B200 SHA-256 bitwise parity
  - Numerical accuracy vs. FP64 reference (BF16 group-tree vs. FP32 slab-butterfly)
  - Non-256-multiple K support (K=1152 Inkling-2-Mini MoE down_proj, K=4128 non-aligned)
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
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_tbik_comparison.json"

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

app = modal.App("fio-probe-tbik-comparison", image=image)

SHAPES = [
    ("qwen3_8b_o_proj_4096x4096", 4096, 4096),
    ("qwen3_8b_down_proj_12288x4096", 12288, 4096),
]
BATCHES = [1, 4, 8, 16, 64, 256, 1024, 2048, 4096]


def _run_device_suite() -> dict[str, Any]:
    import numpy as np
    import torch

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops.collectives import (
        RowParallelLinear,
        canonical_butterfly_fold_slabs,
        tp_slab_butterfly_linear,
    )

    tbik_dir = Path("/tmp/tbik_repo")
    if not tbik_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/nanomaoli/llm_reproducibility.git", str(tbik_dir)],
            check=True,
        )
    tbik_commit = (
        subprocess.check_output(["git", "-C", str(tbik_dir), "rev-parse", "HEAD"]).decode().strip()
    )
    import importlib.util

    tbik_spec = importlib.util.spec_from_file_location(
        "tbik_tree_based_matmul", tbik_dir / "src" / "tbik" / "tree_based_matmul.py"
    )
    assert tbik_spec is not None and tbik_spec.loader is not None
    tbik_mod = importlib.util.module_from_spec(tbik_spec)
    tbik_spec.loader.exec_module(tbik_mod)
    _matmul_tp_persistent_triton = tbik_mod._matmul_tp_persistent_triton
    matmul_tp_persistent = tbik_mod.matmul_tp_persistent

    tml_dir = Path("/tmp/tml_repo")
    if not tml_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/thinking-machines-lab/batch_invariant_ops.git", str(tml_dir)],
            check=True,
        )
    sys.path.insert(0, str(tml_dir))
    import batch_invariant_ops.batch_invariant_ops as tml_mod

    tml_mm = getattr(tml_mod, "matmul_persistent", None) or tml_mod.mm_batch_invariant

    dev = torch.device("cuda:0")
    torch.set_grad_enabled(False)
    dev_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{cc_maj}{cc_min}"

    fio.init_fleet_invariant_ops(dev)

    # Flush >= 3x H100/B200 L2 cache (96 MB * 3 -> 320 MB buffer)
    l2_flush = torch.empty((80 * 1024 * 1024,), dtype=torch.float32, device=dev)
    start_ev = [torch.cuda.Event(enable_timing=True) for _ in range(60)]
    end_ev = [torch.cuda.Event(enable_timing=True) for _ in range(60)]

    def sha16(t: torch.Tensor) -> str:
        arr = t.detach().cpu().contiguous().view(torch.uint16).numpy()
        return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

    def bench_fn(fn, cold_l2: bool, n_warm: int = 20, n_rep: int = 60) -> float:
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

    # Probe whether TBIK's Hopper CUDA wgmma extension compiles and executes on this GPU
    # Run in an isolated child process so `cudaErrorNoKernelImageForDevice` on B200 (sm_100a)
    # does not leave a sticky CUDA error in the parent benchmarking context.
    tbik_cuda_status: dict[str, Any] = {"supported": False, "compile_seconds": None, "error": None}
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
        # Warm in-process cached extension loader
        a_probe = torch.zeros((64, 256), device=dev, dtype=torch.bfloat16)
        b_probe = torch.zeros((256, 128), device=dev, dtype=torch.bfloat16)
        _ = matmul_tp_persistent(a_probe, b_probe)
        torch.cuda.synchronize()
    else:
        err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
        tbik_cuda_status["supported"] = False
        tbik_cuda_status["error"] = err_lines[-1] if err_lines else f"returncode={proc.returncode}"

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

        # FP64 reference at B=256
        ref_fp64_256 = (A_full[:256].double() @ W_kn.double()).float()

        arms: dict[str, Any] = {
            "stock_cublas": lambda a, w_nk=W_nk, w_kn=W_kn: torch.mm(a, w_kn),
            "tml_fixed_tiles": lambda a, w_nk=W_nk, w_kn=W_kn: tml_mm(a, w_kn),
            "tbik_triton": lambda a, w_nk=W_nk, w_kn=W_kn: _matmul_tp_persistent_triton(a, w_kn),
            "ours_tp_butterfly_16slab": lambda a, w_nk=W_nk: tp_slab_butterfly_linear(
                a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16
            ),
            "ours_single_gpu": lambda a, w_nk=W_nk, w_kn=W_kn: fio.batch_invariant_linear(a, w_nk),
        }
        if tbik_cuda_status["supported"]:
            arms["tbik_cuda_hopper"] = lambda a, w_nk=W_nk, w_kn=W_kn: matmul_tp_persistent(a, w_kn)

        arm_metrics: dict[str, Any] = {}
        for arm_name, arm_fn in arms.items():
            # Full B=4096 output for batch-invariance check + B=1 solo row 0
            out_4096 = arm_fn(A_full)
            out_1 = arm_fn(A_full[:1].contiguous())
            u16_4096 = out_4096.view(torch.uint16)
            u16_row0_solo = out_1.view(torch.uint16)[0]

            # FP64 accuracy at B=256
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

        def _tp_tree_flips(
            kernel_fn,
            a_in: torch.Tensor,
            ref_u16: torch.Tensor,
            *,
            w_kn: torch.Tensor = W_kn,
            k_dim: int = K,
        ) -> dict[str, int]:
            flips: dict[str, int] = {}
            for tp_deg in (2, 4, 8):
                parts = [
                    kernel_fn(
                        a_in[:, (r * k_dim) // tp_deg : ((r + 1) * k_dim) // tp_deg].contiguous(),
                        w_kn[(r * k_dim) // tp_deg : ((r + 1) * k_dim) // tp_deg, :].contiguous(),
                    )
                    for r in range(tp_deg)
                ]
                lvl = 1
                while (1 << (lvl - 1)) < tp_deg:
                    step = 1 << lvl
                    half = 1 << (lvl - 1)
                    for left in range(0, tp_deg, step):
                        parts[left] = parts[left] + parts[left + half]
                    lvl += 1
                flips[f"TP{tp_deg}"] = int((parts[0].view(torch.uint16) != ref_u16).sum().item())
            return flips

        row_layers_by_tp: dict[int, list[RowParallelLinear]] = {}
        with torch.device(dev):
            for tp_deg in (2, 4, 8, 16):
                shards = []
                for r in range(tp_deg):
                    layer = RowParallelLinear(
                        in_features=K,
                        out_features=N,
                        tp_size=tp_deg,
                        rank=r,
                        n_slabs_global=16,
                        bias=False,
                        dtype=torch.bfloat16,
                    )
                    layer.load_from_full_weight(W_nk)
                    shards.append(layer)
                row_layers_by_tp[tp_deg] = shards

        # Check TP invariance across TP in {1, 2, 4, 8, 16} at B in {1, 16, 256, 2048}
        tp_checks: dict[str, Any] = {"tbik_triton": {}, "ours_tp_butterfly_16slab": {}}
        if tbik_cuda_status["supported"]:
            tp_checks["tbik_cuda_hopper"] = {}

        for B_tp in (1, 16, 256, 2048):
            a_tp = A_full[:B_tp].contiguous()
            ref_tbik_tr = _matmul_tp_persistent_triton(a_tp, W_kn).view(torch.uint16)
            tp_checks["tbik_triton"][f"B{B_tp}"] = _tp_tree_flips(_matmul_tp_persistent_triton, a_tp, ref_tbik_tr)

            if tbik_cuda_status["supported"]:
                ref_tbik_cu = matmul_tp_persistent(a_tp, W_kn).view(torch.uint16)
                tbik_cu_flips = {"cuda_vs_triton_TP1": int((ref_tbik_cu != ref_tbik_tr).sum().item())}
                tbik_cu_flips.update(_tp_tree_flips(matmul_tp_persistent, a_tp, ref_tbik_cu))
                tp_checks["tbik_cuda_hopper"][f"B{B_tp}"] = tbik_cu_flips

            ref_ours_tp = tp_slab_butterfly_linear(
                a_tp, W_nk, n_local_slabs=16, out_dtype=torch.bfloat16
            ).view(torch.uint16)
            ours_tp_flips: dict[str, int] = {}
            for tp_deg, shards in row_layers_by_tp.items():
                rank_partials = [
                    shards[r].forward_local_partial_fp32(
                        a_tp[:, (r * K) // tp_deg : ((r + 1) * K) // tp_deg].contiguous()
                    )
                    for r in range(tp_deg)
                ]
                folded = canonical_butterfly_fold_slabs(torch.stack(rank_partials, dim=0), out_dtype=torch.bfloat16)
                ours_tp_flips[f"TP{tp_deg}"] = int((folded.view(torch.uint16) != ref_ours_tp).sum().item())
            tp_checks["ours_tp_butterfly_16slab"][f"B{B_tp}"] = ours_tp_flips

        shape_results[shape_name] = {
            "K": K,
            "N": N,
            "arms": arm_metrics,
            "tp_invariance_flips": tp_checks,
        }

    # Non-256-multiple K checks (Inkling-2-Mini MoE down_proj K=1152, N=2304; and K=4128, N=4096)
    non_256_checks: dict[str, Any] = {}
    for idx_n, (label, Kn, Nn) in enumerate(
        (("inkling2_moe_down_1152x2304", 1152, 2304), ("nonaligned_4128x4096", 4128, 4096))
    ):
        gn = torch.Generator(device="cpu").manual_seed(20261299 + idx_n)
        a_n = torch.randn((16, Kn), generator=gn, dtype=torch.float32).to(torch.bfloat16).to(dev).contiguous()
        w_nk_n = (
            (torch.randn((Nn, Kn), generator=gn, dtype=torch.float32) * (Kn**-0.5))
            .to(torch.bfloat16)
            .to(dev)
            .contiguous()
        )
        w_kn_n = w_nk_n.t().contiguous()
        tbik_err = None
        try:
            _ = matmul_tp_persistent(a_n, w_kn_n)
            tbik_ok = True
        except Exception as exc:
            tbik_ok = False
            tbik_err = f"{type(exc).__name__}: {exc}"
        ours_out = fio.batch_invariant_linear(a_n, w_nk_n)
        ours_solo0 = fio.batch_invariant_linear(a_n[:1].contiguous(), w_nk_n)
        flips_ours = int((ours_out[0].view(torch.uint16) != ours_solo0[0].view(torch.uint16)).sum().item())
        entry: dict[str, Any] = {
            "K": Kn,
            "N": Nn,
            "tbik_supported": tbik_ok,
            "tbik_error": tbik_err,
            "ours_single_gpu_row0_flips": flips_ours,
            "ours_single_gpu_sha16": sha16(ours_out),
        }
        if Kn % 8 == 0:
            ours_tp8 = tp_slab_butterfly_linear(a_n, w_nk_n, n_local_slabs=8, out_dtype=torch.bfloat16)
            ours_tp8_0 = tp_slab_butterfly_linear(
                a_n[:1].contiguous(), w_nk_n, n_local_slabs=8, out_dtype=torch.bfloat16
            )
            entry["ours_tp_8slab_row0_flips"] = int(
                (ours_tp8[0].view(torch.uint16) != ours_tp8_0[0].view(torch.uint16)).sum().item()
            )
            entry["ours_tp_8slab_sha16"] = sha16(ours_tp8)
        non_256_checks[label] = entry

    return {
        "device_name": dev_name,
        "compute_capability": cc_str,
        "torch_version": str(torch.__version__),
        "tbik_repo_commit": tbik_commit,
        "tbik_cuda_hopper_backend": tbik_cuda_status,
        "shapes": shape_results,
        "non_256_k_checks": non_256_checks,
    }


@app.function(gpu="H100", timeout=900)
def run_on_h100() -> dict[str, Any]:
    return _run_device_suite()


@app.function(gpu="B200", timeout=900)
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
    for shape_name, _, _ in SHAPES:
        cross_chip[shape_name] = {}
        h_arms = h100_res["shapes"][shape_name]["arms"]
        b_arms = b200_res["shapes"][shape_name]["arms"]
        for arm in sorted(set(h_arms) & set(b_arms)):
            cross_chip[shape_name][arm] = _compare_batch_shas(h_arms[arm]["by_batch"], b_arms[arm]["by_batch"])
        if "tbik_cuda_hopper" in h_arms and "tbik_triton" in b_arms:
            cross_chip[shape_name]["tbik_h100_cuda_vs_b200_triton"] = _compare_batch_shas(
                h_arms["tbik_cuda_hopper"]["by_batch"], b_arms["tbik_triton"]["by_batch"]
            )

    out = {
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "batches": BATCHES,
        "cross_chip_h100_vs_b200_parity": cross_chip,
        "h100": h100_res,
        "b200": b200_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['wall_seconds']}s")
    print("Cross-chip H100 vs B200 parity:", json.dumps(cross_chip, indent=2))
