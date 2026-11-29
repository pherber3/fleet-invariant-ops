#!/usr/bin/env python3
"""
Head-to-Head Cold-L2 Benchmark: PyTorch Default vs. Thinking Machines Lab
`batch_invariant_ops` (optional `[bench]` extra) vs. `fleet_invariant_ops`.

Measures:
  1. Strict 20-batch bitwise parity (`B in [1..4096]`, including primes & odds)
     comparing row `0`, `B//2`, and `B-1` against `B=1` solo execution.
  2. Cold-L2 (`>= 3x L2` flush between every repetition) median latency, IQR,
     TFLOP/s, `% of cuBLAS/PyTorch`, and speedup vs. TML across `B in [1..4096]`.

Usage:
    pip install -e ".[bench]"
    python benchmarks/head_to_head_tml.py --out results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import fleet_invariant_ops as fio

PARITY_BATCHES = [1, 2, 3, 4, 7, 8, 16, 19, 32, 37, 64, 73, 128, 131, 256, 384, 512, 1000, 2048, 4096]
BENCH_BATCHES = [1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096]


def load_upstream_tml() -> dict[str, Any]:
    try:
        import batch_invariant_ops as tml_pkg
        import batch_invariant_ops.batch_invariant_ops as tml_mod

        return {
            "available": True,
            "pkg": tml_pkg,
            "mm": getattr(tml_mod, "matmul_persistent", None) or getattr(tml_mod, "mm_batch_invariant", None),
            "log_softmax": getattr(tml_mod, "_log_softmax_batch_invariant", None)
            or getattr(tml_mod, "log_softmax_batch_invariant", None),
            "mean": getattr(tml_mod, "mean_batch_invariant", None),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def seeded_bf16(shape: tuple[int, ...], seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(torch.bfloat16).contiguous().to(device)


def check_parity_2d(fn, x_full: torch.Tensor, batches: list[int]) -> dict[str, Any]:
    solo_cache: dict[int, torch.Tensor] = {}

    def get_solo(idx: int) -> torch.Tensor:
        if idx not in solo_cache:
            solo_cache[idx] = fn(x_full[idx:idx + 1].contiguous()).view(torch.uint16)[0].clone()
        return solo_cache[idx]

    tot_el = 0
    tot_miss = 0
    digests: dict[str, str] = {}
    for B in batches:
        out_b = fn(x_full[:B].contiguous()).view(torch.uint16)
        idxs = sorted({0, B // 2, B - 1})
        chunks = []
        for idx in idxs:
            ref = get_solo(idx)
            got = out_b[idx]
            tot_el += int(ref.numel())
            tot_miss += int((got != ref).sum().item())
            chunks.append(got.cpu().numpy().tobytes())
        digests[str(B)] = hashlib.sha256(b"".join(chunks)).hexdigest()
    return {
        "total_elements_checked": tot_el,
        "total_bit_mismatches": tot_miss,
        "strict_bitwise_pass": (tot_miss == 0),
        "sha256_by_B": digests,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Head-to-head cold-L2 benchmark for fleet-invariant-ops.")
    parser.add_argument("--out", type=str, default="", help="Optional JSON path to save full metrics.")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--reps", type=int, default=25)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for benchmarks/head_to_head_tml.py.")

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    l2_bytes = getattr(props, "L2_cache_size", 64 * 1024 * 1024)
    flush_bytes = max(3 * l2_bytes, 256 * 1024 * 1024)
    flush_buf = torch.ones((flush_bytes // 4,), device=dev, dtype=torch.float32)

    def bench_cold(fn) -> dict[str, float]:
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize(dev)
        ts: list[float] = []
        for _ in range(args.reps):
            _ = flush_buf.sum()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize(dev)
            ts.append(float(e0.elapsed_time(e1)))
        ts.sort()
        n = len(ts)
        return {
            "median_ms": round(statistics.median(ts), 5),
            "iqr_ms": round(ts[(3 * n) // 4] - ts[n // 4], 5),
            "min_ms": round(ts[0], 5),
        }

    init_meta = fio.init_fleet_invariant_ops(dev)
    tml = load_upstream_tml()
    print(
        f"Device: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"flush={flush_bytes // (1024**2)} MiB) | atom={init_meta['silicon_probe']['dominant_atom_class']} | "
        f"upstream_tml={tml['available']}"
    )

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "sm_count": props.multi_processor_count,
        "init_meta": init_meta,
        "upstream_tml_available": tml["available"],
        "mm": {},
        "reductions": {},
    }

    mm_shapes = [
        ("4096x4096", 4096, 4096, 1001),
        ("4096x14336", 4096, 14336, 1002),
        ("nonaligned_K4128x4096", 4128, 4096, 1003),
        ("narrow_4096x512", 4096, 512, 1004),
        ("narrow_14336x1024", 14336, 1024, 1005),
    ]
    for label, K, N, seed in mm_shapes:
        x = seeded_bf16((4096, K), seed, dev)
        w = seeded_bf16((K, N), seed + 50, dev)
        p_cb = check_parity_2d(lambda t, w=w: torch.mm(t, w), x, PARITY_BATCHES)
        p_fio = check_parity_2d(lambda t, w=w: fio.batch_invariant_mm(t, w), x, PARITY_BATCHES)
        print(
            f"[PARITY mm {label}] cuBLAS_miss={p_cb['total_bit_mismatches']} "
            f"fleet_invariant_miss={p_fio['total_bit_mismatches']}"
        )
        rows = []
        for B in BENCH_BATCHES:
            xb = x[:B].contiguous()
            flops = 2.0 * B * N * K
            t_cb = bench_cold(lambda xb=xb, w=w: torch.mm(xb, w))
            t_fio = bench_cold(lambda xb=xb, w=w: fio.batch_invariant_mm(xb, w))
            t_tml = bench_cold(lambda xb=xb, w=w: tml["mm"](xb, w)) if (tml["available"] and tml["mm"]) else None
            row = {
                "B": B,
                "cublas_ms": t_cb["median_ms"],
                "fio_ms": t_fio["median_ms"],
                "fio_tflops": round(flops / (t_fio["median_ms"] * 1e-3) / 1e12, 2),
                "fio_vs_cublas_pct": round(100.0 * t_cb["median_ms"] / t_fio["median_ms"], 1),
            }
            if t_tml is not None:
                row["tml_ms"] = t_tml["median_ms"]
                row["fio_speedup_vs_tml"] = round(t_tml["median_ms"] / t_fio["median_ms"], 3)
            rows.append(row)
            print(
                f"  mm {label:22s} B={B:4d} | cuBLAS={row['cublas_ms']:.4f}ms | "
                f"fio={row['fio_ms']:.4f}ms ({row['fio_vs_cublas_pct']:5.1f}% cuBLAS, "
                f"{row['fio_tflops']:7.2f} TF, {row.get('fio_speedup_vs_tml', 0):.2f}x TML)"
            )
        report["mm"][label] = {"parity_cublas": p_cb["total_bit_mismatches"], "parity_fio": p_fio, "sweep": rows}
        del x, w

    def _tml_lsm(t: torch.Tensor) -> torch.Tensor:
        fn = tml["log_softmax"]
        try:
            return fn(t, -1, False)
        except TypeError:
            return fn(t, -1)

    red_specs = [
        ("log_softmax_V4096", "log_softmax", 4096, 3001, True),
        ("log_softmax_V32000", "log_softmax", 32000, 3004, True),
        ("log_softmax_V128256", "log_softmax", 128256, 3006, True),
        ("log_softmax_V201088", "log_softmax", 201088, 3009, True),
        ("log_softmax_V248320", "log_softmax", 248320, 3008, True),
        ("softmax_V4096", "softmax", 4096, 3301, False),
        ("softmax_V32000", "softmax", 32000, 3302, False),
        ("mean_V4096", "mean", 4096, 3002, True),
        ("mean_V32000", "mean", 32000, 3005, True),
        ("rmsnorm_D4096", "rmsnorm", 4096, 3003, False),
        ("swiglu_D4096", "swiglu", 4096, 3401, False),
    ]
    for label, kind, V, seed, tml_overrides in red_specs:
        x = seeded_bf16((4096, 2 * V if kind == "swiglu" else V), seed, dev)
        w_rms = seeded_bf16((V,), seed + 77, dev) if kind == "rmsnorm" else None
        if kind == "log_softmax":
            def fn_pt(t):
                return F.log_softmax(t, dim=-1)

            fn_fio = fio.batch_invariant_log_softmax
            fn_tml = _tml_lsm if (tml["available"] and tml["log_softmax"]) else None
        elif kind == "softmax":
            def fn_pt(t):
                return F.softmax(t, dim=-1)

            fn_fio = fio.batch_invariant_softmax
            fn_tml = fn_pt if tml["available"] else None
        elif kind == "mean":
            def fn_pt(t):
                return torch.mean(t, dim=-1)

            def fn_fio(t):
                return fio.batch_invariant_mean(t, dim=-1)

            def _tml_mean_fn(t):
                return tml["mean"](t, [-1], False)

            fn_tml = _tml_mean_fn if (tml["available"] and tml["mean"]) else None
        elif kind == "rmsnorm":
            assert w_rms is not None

            def fn_pt(t, w_rms=w_rms, V=V):
                return F.rms_norm(t, (V,), w_rms, 1e-6)

            def fn_fio(t, w_rms=w_rms):
                return fio.batch_invariant_rmsnorm(t, w_rms, eps=1e-6)

            fn_tml = fn_pt if tml["available"] else None
        else:
            def fn_pt(t, V=V):
                return F.silu(t[..., :V]) * t[..., V:]

            fn_fio = fio.batch_invariant_swiglu
            fn_tml = fn_pt if tml["available"] else None

        p_fio = check_parity_2d(fn_fio, x, PARITY_BATCHES)
        rows = []
        for B in [1, 8, 32, 128, 256, 512, 2048, 4096]:
            xb = x[:B].contiguous()
            t_pt = bench_cold(lambda xb=xb, f=fn_pt: f(xb))
            t_fio = bench_cold(lambda xb=xb, f=fn_fio: f(xb))
            t_tml = None
            if fn_tml is not None:
                if tml_overrides:
                    t_tml = bench_cold(lambda xb=xb, f=fn_tml: f(xb))
                else:
                    with tml["pkg"].set_batch_invariant_mode(True):
                        t_tml = bench_cold(lambda xb=xb, f=fn_tml: f(xb))
            row: dict[str, Any] = {
                "B": B,
                "V": V,
                "tml_overrides_op": tml_overrides,
                "pytorch_ms": t_pt["median_ms"],
                "fio_ms": t_fio["median_ms"],
                "fio_vs_pytorch_pct": round(100.0 * t_pt["median_ms"] / t_fio["median_ms"], 1),
            }
            if t_tml is not None:
                row["tml_ms"] = t_tml["median_ms"]
                row["fio_speedup_vs_tml"] = round(t_tml["median_ms"] / t_fio["median_ms"], 3)
            rows.append(row)
            print(
                f"  {label:20s} B={B:4d} | PT={row['pytorch_ms']:.4f}ms | "
                f"fio={row['fio_ms']:.4f}ms ({row['fio_vs_pytorch_pct']:5.1f}% PT, "
                f"{row.get('fio_speedup_vs_tml', 0):.2f}x TML)"
            )
        report["reductions"][label] = {"tml_overrides_op": tml_overrides, "parity_fio": p_fio, "sweep": rows}
        del x, w_rms

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved benchmark report to {args.out}")


if __name__ == "__main__":
    main()
