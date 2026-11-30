#!/usr/bin/env python3
"""
Phase B1 (`4x H100` = 4 GPUs max):
  Refresh `h100_4gpu_tp_oneshot_results.json`:
    - `4x H100` (`sm_90`) `TP in {1, 2, 4} x B in [1, 3, 8, 16, 37, 128, 512, 2048]`
      `24/24` SHA-256 parity across `stock`, `tml`, and `ours`.
    - `NVLinkOneShotButterfly` standalone AllReduce Eager + CUDAGraph latency (`16 KB .. 64 MB`).
    - Cross-fleet `B200 TP=1` vs `H100 TP=2 One-Shot` SHA-256 verification using the
      fresh post-`/simplify` `b200_crossfleet_ref.json` produced in Phase A!
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git")
    .run_commands(
        "pip install --no-cache-dir numpy pytest && "
        "pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128"
    )
    .add_local_dir(str(REPO_ROOT / "src"), "/workspace/fleet-invariant-ops/src")
)

app = modal.App("fio-final-ops-phase-b1-tp4", image=image)

BATCH_LIST_TP = [1, 3, 8, 16, 37, 128, 512, 2048]
ALLREDUCE_SIZES_BYTES = [
    16 * 1024,
    64 * 1024,
    256 * 1024,
    1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
    64 * 1024 * 1024,
]


def _ensure_tml_installed() -> None:
    tml_dir = Path("/tmp/upstream_tml_repo")
    if not tml_dir.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/thinking-machines-lab/batch_invariant_ops.git",
                str(tml_dir),
            ],
            check=True,
        )
    if str(tml_dir) not in sys.path:
        sys.path.insert(0, str(tml_dir))


def _tp4_worker(rank: int, tp_size: int, port: int, out_dir_str: str, b200_ref_json: str) -> None:
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    _ensure_tml_installed()
    import batch_invariant_ops.batch_invariant_ops as tml_mod

    import fleet_invariant_ops as fio
    from fleet_invariant_ops._prim_rn import _fadd_rn, _fdiv_rn, _fmul_rn, _fsqrt_rn, _fsub_rn
    from fleet_invariant_ops.collectives.canonical_allreduce import canonical_nvlink_butterfly_allreduce_fp32
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import MAX_ONESHOT_BYTES, NVLinkOneShotButterfly
    from fleet_invariant_ops.collectives.tp_layers import _tp_slab_bfly_gemm

    @triton.jit
    def _rmsnorm_rn_kernel(x_ptr, w_ptr, out_ptr, stride_xm, stride_om, D, eps, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sq = tl.where(mask, _fmul_rn(x, x), -0.0)
        mean_sq = _fdiv_rn(tl.sum(sq, axis=0), tl.full((), D, dtype=tl.float32))
        inv_rms = _fdiv_rn(tl.full((), 1.0, dtype=tl.float32), _fsqrt_rn(_fadd_rn(mean_sq, eps)))
        y = _fmul_rn(_fmul_rn(x, inv_rms), w)
        tl.store(out_ptr + row * stride_om + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_rn_kernel(gate_ptr, up_ptr, out_ptr, n_elems, BLOCK_E: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < n_elems
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = _fdiv_rn(
            tl.full((BLOCK_E,), 1.0, dtype=tl.float32),
            _fadd_rn(tl.full((BLOCK_E,), 1.0, dtype=tl.float32), libdevice.exp(-g)),
        )
        tl.store(out_ptr + offs, _fmul_rn(_fmul_rn(g, sig), u).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rope_rn_kernel(
        x_ptr, cos_ptr, sin_ptr, out_ptr, pos_start, T_q,
        stride_xb, stride_xt, stride_xh, stride_cs_p, HALF_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_bt // T_q
        t = pid_bt % T_q
        pos = pos_start + t
        offs = tl.arange(0, HALF_D)
        base = b * stride_xb + t * stride_xt + h * stride_xh
        x0 = tl.load(x_ptr + base + offs).to(tl.float32)
        x1 = tl.load(x_ptr + base + HALF_D + offs).to(tl.float32)
        c = tl.load(cos_ptr + pos * stride_cs_p + offs)
        s = tl.load(sin_ptr + pos * stride_cs_p + offs)
        tl.store(out_ptr + base + offs, _fsub_rn(_fmul_rn(x0, c), _fmul_rn(x1, s)).to(tl.bfloat16))
        tl.store(out_ptr + base + HALF_D + offs, _fadd_rn(_fmul_rn(x0, s), _fmul_rn(x1, c)).to(tl.bfloat16))

    @triton.jit
    def _attn_rn_kernel(
        q_ptr, k_ptr, v_ptr, out_ptr, T_q, pos_start,
        stride_qb, stride_qt, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_ob, stride_ot, stride_oh,
        sm_scale, GQA_RATIO: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_KV: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        h_q = tl.program_id(1)
        b = pid_bt // T_q
        t_q = pid_bt % T_q
        q_pos = pos_start + t_q
        h_kv = h_q // GQA_RATIO
        offs_d = tl.arange(0, HEAD_DIM)
        offs_kv = tl.arange(0, BLOCK_KV)
        q_vec = tl.load(q_ptr + b * stride_qb + t_q * stride_qt + h_q * stride_qh + offs_d).to(tl.float32)
        k_base = k_ptr + b * stride_kb + h_kv * stride_kh
        v_base = v_ptr + b * stride_vb + h_kv * stride_vh
        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.full((), 0.0, dtype=tl.float32)
        acc = tl.full((HEAD_DIM,), -0.0, dtype=tl.float32)
        kv_len = q_pos + 1
        for ti in range(tl.cdiv(kv_len, BLOCK_KV)):
            k_idx = ti * BLOCK_KV + offs_kv
            k_mask = k_idx < kv_len
            k_t = tl.load(k_base + k_idx[:, None] * stride_kt + offs_d[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
            v_t = tl.load(v_base + k_idx[:, None] * stride_vt + offs_d[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
            scores = tl.where(k_mask, _fmul_rn(tl.sum(_fmul_rn(k_t, q_vec[None, :]), axis=1), sm_scale), -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.where(m_i == -float("inf"), 0.0, libdevice.exp(_fsub_rn(m_i, m_new)))
            p = tl.where(k_mask, libdevice.exp(_fsub_rn(scores, m_new)), 0.0)
            l_i = _fadd_rn(_fmul_rn(l_i, alpha), tl.sum(p, axis=0))
            acc = _fadd_rn(_fmul_rn(acc, alpha), tl.sum(_fmul_rn(p[:, None], v_t), axis=0))
            m_i = m_new
        tl.store(out_ptr + b * stride_ob + t_q * stride_ot + h_q * stride_oh + offs_d, _fdiv_rn(acc, l_i).to(tl.bfloat16))

    @triton.jit
    def _lsm_rn_kernel(x_ptr, out_f32_ptr, out_bf16_ptr, stride_xm, stride_om, V, BLOCK_V: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=0)
        ex = tl.where(mask, libdevice.exp(_fsub_rn(x, m)), -0.0)
        lse = _fadd_rn(m, libdevice.log(tl.sum(ex, axis=0)))
        lp = _fsub_rn(x, lse)
        tl.store(out_f32_ptr + row * stride_om + offs, lp, mask=mask)
        tl.store(out_bf16_ptr + row * stride_om + offs, lp.to(tl.bfloat16), mask=mask)

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    fio.init_fleet_invariant_ops(device)

    if tp_size > 1:
        dist.init_process_group(backend="nccl", rank=rank, world_size=tp_size)
        group = dist.group.WORLD
    else:
        group = None

    oneshot: NVLinkOneShotButterfly | None = None
    try:
        out_dir = Path(out_dir_str)
        flush_buf = torch.ones((64 * 1024 * 1024,), device=device, dtype=torch.float32)

        def bench_eager(fn, warmup: int = 5, reps: int = 15) -> dict[str, float]:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(device)
            if group is not None and tp_size > 1:
                dist.barrier(group=group)
            ts: list[float] = []
            for _ in range(reps):
                _ = flush_buf.sum()
                if group is not None and tp_size > 1:
                    torch.cuda.synchronize(device)
                    dist.barrier(group=group)
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn()
                e1.record()
                torch.cuda.synchronize(device)
                ts.append(float(e0.elapsed_time(e1)))
            ts.sort()
            n = len(ts)
            return {"median_ms": round(statistics.median(ts), 4), "iqr_ms": round(ts[(3 * n) // 4] - ts[n // 4], 4)}

        def bench_cg(fn, warmup: int = 4, reps: int = 20) -> dict[str, Any]:
            try:
                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(s):
                    for _ in range(warmup):
                        fn()
                torch.cuda.current_stream(device).wait_stream(s)
                torch.cuda.synchronize(device)
                if group is not None and tp_size > 1:
                    dist.barrier(group=group)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    fn()
                torch.cuda.synchronize(device)
                if group is not None and tp_size > 1:
                    dist.barrier(group=group)
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize(device)
                ts: list[float] = []
                for _ in range(reps):
                    _ = flush_buf.sum()
                    if group is not None and tp_size > 1:
                        torch.cuda.synchronize(device)
                        dist.barrier(group=group)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    g.replay()
                    e1.record()
                    torch.cuda.synchronize(device)
                    ts.append(float(e0.elapsed_time(e1)))
                del g
                ts.sort()
                n = len(ts)
                return {
                    "captured": True,
                    "median_ms": round(statistics.median(ts), 4),
                    "iqr_ms": round(ts[(3 * n) // 4] - ts[n // 4], 4),
                }
            except Exception as exc:
                return {"captured": False, "error": str(exc)[:200]}

        if tp_size > 1:
            oneshot = NVLinkOneShotButterfly(rank=rank, tp_size=tp_size, group=group, buf_bytes=MAX_ONESHOT_BYTES)
            assert oneshot.p2p_ready

        # 1. Standalone AllReduce Benchmark across ALL 7 sizes (16 KB .. 64 MB), Eager + CUDAGraph
        ar_rows: list[dict[str, Any]] = []
        if tp_size > 1:
            assert oneshot is not None
            for nbytes in ALLREDUCE_SIZES_BYTES:
                n_f32 = nbytes // 4
                n_bf16 = nbytes // 2
                g_loc = torch.Generator(device="cpu").manual_seed(9000 + rank * 37 + nbytes)
                x_f32 = torch.randn((n_f32,), generator=g_loc, dtype=torch.float32).to(device)
                x_bf16 = torch.randn((n_bf16,), generator=g_loc, dtype=torch.bfloat16).to(device)

                y_ag = canonical_nvlink_butterfly_allreduce_fp32(x_f32, group=group, algo="allgather_bfly")
                y_os32 = oneshot.allreduce(x_f32, out_dtype=torch.float32)
                y_os16 = oneshot.allreduce(x_f32, out_dtype=torch.bfloat16)
                miss32 = int((y_os32.view(torch.uint32) != y_ag.view(torch.uint32)).sum().item())
                miss16 = int((y_os16.view(torch.uint16) != y_ag.to(torch.bfloat16).view(torch.uint16)).sum().item())
                assert miss32 == 0 and miss16 == 0, f"IPC mismatch at {nbytes}: f32={miss32} bf16={miss16}"

                buf_nccl32 = x_f32.clone()
                buf_nccl16 = x_bf16.clone()
                out32 = torch.empty_like(x_f32)
                out16 = torch.empty((n_f32,), device=device, dtype=torch.bfloat16)

                t_nccl32 = bench_eager(lambda b=buf_nccl32: dist.all_reduce(b, op=dist.ReduceOp.SUM, group=group))
                t_nccl16 = bench_eager(lambda b=buf_nccl16: dist.all_reduce(b, op=dist.ReduceOp.SUM, group=group))
                t_os32 = bench_eager(lambda x=x_f32, o=out32: oneshot.allreduce(x, out_dtype=torch.float32, out=o))
                t_os16 = bench_eager(lambda x=x_f32, o=out16: oneshot.allreduce(x, out_dtype=torch.bfloat16, out=o))
                t_os32_cg = bench_cg(lambda x=x_f32, o=out32: oneshot.allreduce(x, out_dtype=torch.float32, out=o))
                t_os16_cg = bench_cg(lambda x=x_f32, o=out16: oneshot.allreduce(x, out_dtype=torch.bfloat16, out=o))
                t_nccl32_cg = bench_cg(lambda b=buf_nccl32: dist.all_reduce(b, op=dist.ReduceOp.SUM, group=group))

                if rank == 0:
                    mode_tag = "oneshot_1phase" if nbytes <= 2 * 1024 * 1024 else "twoshot_rs_ag"
                    row = {
                        "tp": tp_size,
                        "payload_bytes": nbytes,
                        "payload_kb": nbytes // 1024,
                        "ipc_mode": mode_tag,
                        "used_oneshot": True,
                        "bit_mismatches_vs_allgather_f32": miss32,
                        "bit_mismatches_vs_allgather_bf16": miss16,
                        "nccl_f32_ms": t_nccl32["median_ms"],
                        "nccl_bf16_ms": t_nccl16["median_ms"],
                        "oneshot_f32_ms": t_os32["median_ms"],
                        "oneshot_bf16_ms": t_os16["median_ms"],
                        "oneshot_vs_nccl_f32_ratio": round(t_os32["median_ms"] / max(1e-6, t_nccl32["median_ms"]), 3),
                        "oneshot_cudagraph_ms": t_os32_cg.get("median_ms"),
                        "oneshot_bf16_cudagraph_ms": t_os16_cg.get("median_ms"),
                        "nccl_f32_cudagraph_ms": t_nccl32_cg.get("median_ms"),
                    }
                    ar_rows.append(row)
                    print(
                        f"  [AR TP={tp_size} {nbytes//1024:5d}KB {mode_tag:14s}] "
                        f"Eager: OS={t_os32['median_ms']:.4f}ms vs NCCL={t_nccl32['median_ms']:.4f}ms | "
                        f"CG: OS={t_os32_cg.get('median_ms')}ms vs NCCL={t_nccl32_cg.get('median_ms')}ms",
                        flush=True,
                    )

        # 2. Build deterministic 4-layer D=4096 GQA Transformer weights (seed=20261128)
        D, FFN, H_q, H_kv, V = 4096, 14336, 32, 8, 32000
        head_dim = D // H_q
        kv_dim = H_kv * head_dim
        g_w = torch.Generator(device="cpu").manual_seed(20261128)
        w_hash = hashlib.sha256()

        def _w(sh: tuple[int, ...], std: float) -> torch.Tensor:
            t = (torch.randn(sh, generator=g_w, dtype=torch.float32) * std).to(torch.bfloat16).contiguous()
            w_hash.update(t.view(torch.uint16).numpy().tobytes())
            return t

        def _nm(dim: int) -> torch.Tensor:
            t = (1.0 + 0.05 * torch.randn((dim,), generator=g_w, dtype=torch.float32)).to(torch.bfloat16).contiguous()
            w_hash.update(t.view(torch.uint16).numpy().tobytes())
            return t

        embed_cpu = _w((V, D), 0.05)
        fnorm_cpu = _nm(D)
        lm_head_cpu = _w((V, D), 1.0 / math.sqrt(D))
        layers_cpu = [
            {
                "norm1": _nm(D),
                "wq": _w((D, D), 1.0 / math.sqrt(D)),
                "wk": _w((kv_dim, D), 1.0 / math.sqrt(D)),
                "wv": _w((kv_dim, D), 1.0 / math.sqrt(D)),
                "wo": _w((D, D), 1.0 / math.sqrt(D)),
                "norm2": _nm(D),
                "wgate": _w((FFN, D), 1.0 / math.sqrt(D)),
                "wup": _w((FFN, D), 1.0 / math.sqrt(D)),
                "wdown": _w((D, FFN), 1.0 / math.sqrt(FFN)),
            }
            for _ in range(4)
        ]
        weight_sha256 = w_hash.hexdigest()
        assert weight_sha256.startswith("9b216a8eb75f6c74"), f"Unexpected weight_sha256={weight_sha256}"

        pos_arr = np.arange(256, dtype=np.float64)[:, None]
        freqs = 1.0 / (500000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))[None, :]
        cos_gpu = torch.from_numpy(np.cos(pos_arr * freqs).astype(np.float32)).to(device).contiguous()
        sin_gpu = torch.from_numpy(np.sin(pos_arr * freqs).astype(np.float32)).to(device).contiguous()

        q_s = D // tp_size
        kv_s = kv_dim // tp_size
        ffn_s = FFN // tp_size
        sharded = {
            "embed": embed_cpu.to(device).contiguous(),
            "final_norm": fnorm_cpu.to(device).contiguous(),
            "lm_head": lm_head_cpu.to(device).contiguous(),
            "layers": [
                {
                    "norm1": lw["norm1"].to(device).contiguous(),
                    "wq": lw["wq"][rank * q_s : (rank + 1) * q_s, :].to(device).contiguous(),
                    "wk": lw["wk"][rank * kv_s : (rank + 1) * kv_s, :].to(device).contiguous(),
                    "wv": lw["wv"][rank * kv_s : (rank + 1) * kv_s, :].to(device).contiguous(),
                    "wo": lw["wo"][:, rank * q_s : (rank + 1) * q_s].to(device).contiguous(),
                    "norm2": lw["norm2"].to(device).contiguous(),
                    "wgate": lw["wgate"][rank * ffn_s : (rank + 1) * ffn_s, :].to(device).contiguous(),
                    "wup": lw["wup"][rank * ffn_s : (rank + 1) * ffn_s, :].to(device).contiguous(),
                    "wdown": lw["wdown"][:, rank * ffn_s : (rank + 1) * ffn_s].to(device).contiguous(),
                }
                for lw in layers_cpu
            ],
        }
        del embed_cpu, fnorm_cpu, lm_head_cpu, layers_cpu

        tml_mm = getattr(tml_mod, "matmul_persistent", None) or tml_mod.mm_batch_invariant
        tml_lsm = tml_mod._log_softmax_batch_invariant
        tml_mean = tml_mod.mean_batch_invariant

        H_q_loc = H_q // tp_size
        H_kv_loc = H_kv // tp_size
        gqa_loc = H_q_loc // H_kv_loc
        n_local_slabs = 8 // tp_size

        def _rn_rmsnorm(x_t: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
            orig = x_t.shape
            x2 = x_t.contiguous().view(-1, D)
            out = torch.empty_like(x2)
            _rmsnorm_rn_kernel[(x2.shape[0],)](x2, w_t, out, x2.stride(0), out.stride(0), D, 1e-6, BLOCK_D=4096, num_warps=8)
            return out.view(orig)

        def _rn_rope(x_t: torch.Tensor, pos_start: int) -> torch.Tensor:
            B_, T_, H_, _ = x_t.shape
            xc = x_t.contiguous()
            out = torch.empty_like(xc)
            _rope_rn_kernel[(B_ * T_, H_)](
                xc, cos_gpu, sin_gpu, out, pos_start, T_,
                xc.stride(0), xc.stride(1), xc.stride(2), cos_gpu.stride(0), HALF_D=64, num_warps=2,
            )
            return out

        def _stock_rope(x_t: torch.Tensor, pos_start: int) -> torch.Tensor:
            T_ = x_t.shape[1]
            c = cos_gpu[pos_start : pos_start + T_][None, :, None, :]
            s = sin_gpu[pos_start : pos_start + T_][None, :, None, :]
            x0, x1 = x_t[..., :64].float(), x_t[..., 64:].float()
            return torch.cat([(x0 * c - x1 * s).to(torch.bfloat16), (x0 * s + x1 * c).to(torch.bfloat16)], dim=-1)

        def _rn_swiglu(g_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(g_t)
            n_el = g_t.numel()
            _swiglu_rn_kernel[(triton.cdiv(n_el, 1024),)](g_t.view(-1), u_t.view(-1), out.view(-1), n_el, BLOCK_E=1024, num_warps=4)
            return out

        def _rn_attn(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor, pos_start: int) -> torch.Tensor:
            B_, T_, H_, _ = q_t.shape
            qc, kc, vc = q_t.contiguous(), k_t.contiguous(), v_t.contiguous()
            out = torch.empty_like(qc)
            _attn_rn_kernel[(B_ * T_, H_)](
                qc, kc, vc, out, T_, pos_start,
                qc.stride(0), qc.stride(1), qc.stride(2),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                out.stride(0), out.stride(1), out.stride(2),
                float(1.0 / math.sqrt(head_dim)), GQA_RATIO=gqa_loc, HEAD_DIM=head_dim, BLOCK_KV=32, num_warps=4,
            )
            return out

        def _rn_lsm(logits_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            orig = logits_t.shape
            x2 = logits_t.contiguous().view(-1, V)
            M_ = x2.shape[0]
            o32 = torch.empty((M_, V), device=device, dtype=torch.float32)
            o16 = torch.empty((M_, V), device=device, dtype=torch.bfloat16)
            _lsm_rn_kernel[(M_,)](x2, o32, o16, x2.stride(0), o32.stride(0), V, BLOCK_V=32768, num_warps=16)
            return o32.view(orig), o16.view(orig)

        def forward_stack(
            token_ids: torch.Tensor,
            stack: str,
            kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
            pos_start: int = 0,
        ):
            B_, T_q = token_ids.shape
            M_ = B_ * T_q
            x = F.embedding(token_ids, sharded["embed"])
            new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []

            for li, lw in enumerate(sharded["layers"]):
                if stack == "ours":
                    h2 = _rn_rmsnorm(x, lw["norm1"]).view(M_, D)
                    q = _tp_slab_bfly_gemm(h2, lw["wq"], 1, torch.bfloat16).view(B_, T_q, H_q_loc, head_dim)
                    k = _tp_slab_bfly_gemm(h2, lw["wk"], 1, torch.bfloat16).view(B_, T_q, H_kv_loc, head_dim)
                    v = _tp_slab_bfly_gemm(h2, lw["wv"], 1, torch.bfloat16).view(B_, T_q, H_kv_loc, head_dim)
                    q = _rn_rope(q, pos_start)
                    k = _rn_rope(k, pos_start)
                elif stack == "tml":
                    xf = x.view(M_, D).float()
                    h2 = ((xf * torch.rsqrt(tml_mean(xf * xf, [-1], True) + 1e-6)).to(torch.bfloat16) * lw["norm1"])
                    q = tml_mm(h2, lw["wq"].t()).view(B_, T_q, H_q_loc, head_dim)
                    k = tml_mm(h2, lw["wk"].t()).view(B_, T_q, H_kv_loc, head_dim)
                    v = tml_mm(h2, lw["wv"].t()).view(B_, T_q, H_kv_loc, head_dim)
                    q = _stock_rope(q, pos_start)
                    k = _stock_rope(k, pos_start)
                else:
                    h2 = F.rms_norm(x, (D,), lw["norm1"], 1e-6).view(M_, D)
                    q = F.linear(h2, lw["wq"]).view(B_, T_q, H_q_loc, head_dim)
                    k = F.linear(h2, lw["wk"]).view(B_, T_q, H_kv_loc, head_dim)
                    v = F.linear(h2, lw["wv"]).view(B_, T_q, H_kv_loc, head_dim)
                    q = _stock_rope(q, pos_start)
                    k = _stock_rope(k, pos_start)

                if kv_cache is not None:
                    k_full = torch.cat([kv_cache[li][0], k], dim=1)
                    v_full = torch.cat([kv_cache[li][1], v], dim=1)
                else:
                    k_full, v_full = k, v
                new_kv.append((k_full, v_full))

                if stack == "ours":
                    attn_out = _rn_attn(q, k_full, v_full, pos_start).reshape(M_, H_q_loc * head_dim)
                    if tp_size == 1:
                        o_full = _tp_slab_bfly_gemm(attn_out, lw["wo"], n_local_slabs, torch.bfloat16)
                    else:
                        assert oneshot is not None
                        o_part = _tp_slab_bfly_gemm(attn_out, lw["wo"], n_local_slabs, torch.float32)
                        o_full = oneshot.allreduce(o_part, out_dtype=torch.bfloat16)
                else:
                    qt = q.transpose(1, 2)
                    kt = k_full.transpose(1, 2)
                    vt = v_full.transpose(1, 2)
                    is_c = T_q > 1 and pos_start == 0
                    attn_out = (
                        F.scaled_dot_product_attention(qt, kt, vt, is_causal=is_c, enable_gqa=True)
                        .transpose(1, 2)
                        .contiguous()
                        .view(M_, H_q_loc * head_dim)
                    )
                    o_full = tml_mm(attn_out, lw["wo"].t()) if stack == "tml" else F.linear(attn_out, lw["wo"])
                    if tp_size > 1:
                        dist.all_reduce(o_full, op=dist.ReduceOp.SUM, group=group)

                x = x + o_full.view(B_, T_q, D)

                if stack == "ours":
                    h2 = _rn_rmsnorm(x, lw["norm2"]).view(M_, D)
                    gate = _tp_slab_bfly_gemm(h2, lw["wgate"], 1, torch.bfloat16)
                    up = _tp_slab_bfly_gemm(h2, lw["wup"], 1, torch.bfloat16)
                    ffn_act = _rn_swiglu(gate, up)
                    if tp_size == 1:
                        d_full = _tp_slab_bfly_gemm(ffn_act, lw["wdown"], n_local_slabs, torch.bfloat16)
                    else:
                        assert oneshot is not None
                        d_part = _tp_slab_bfly_gemm(ffn_act, lw["wdown"], n_local_slabs, torch.float32)
                        d_full = oneshot.allreduce(d_part, out_dtype=torch.bfloat16)
                elif stack == "tml":
                    xf = x.view(M_, D).float()
                    h2 = ((xf * torch.rsqrt(tml_mean(xf * xf, [-1], True) + 1e-6)).to(torch.bfloat16) * lw["norm2"])
                    ffn_act = F.silu(tml_mm(h2, lw["wgate"].t())) * tml_mm(h2, lw["wup"].t())
                    d_full = tml_mm(ffn_act, lw["wdown"].t())
                    if tp_size > 1:
                        dist.all_reduce(d_full, op=dist.ReduceOp.SUM, group=group)
                else:
                    h2 = F.rms_norm(x, (D,), lw["norm2"], 1e-6).view(M_, D)
                    ffn_act = F.silu(F.linear(h2, lw["wgate"])) * F.linear(h2, lw["wup"])
                    d_full = F.linear(ffn_act, lw["wdown"])
                    if tp_size > 1:
                        dist.all_reduce(d_full, op=dist.ReduceOp.SUM, group=group)

                x = x + d_full.view(B_, T_q, D)

            if stack == "ours":
                xn = _rn_rmsnorm(x, sharded["final_norm"]).view(M_, D)
                logits = _tp_slab_bfly_gemm(xn, sharded["lm_head"], 1, torch.bfloat16).view(B_, T_q, V)
                lp32, lp16 = _rn_lsm(logits)
            elif stack == "tml":
                xf = x.view(M_, D).float()
                xn = ((xf * torch.rsqrt(tml_mean(xf * xf, [-1], True) + 1e-6)).to(torch.bfloat16) * sharded["final_norm"]).view(M_, D)
                logits = tml_mm(xn, sharded["lm_head"].t()).view(B_, T_q, V)
                try:
                    lp16 = tml_lsm(logits.view(M_, V), -1, False).view(B_, T_q, V)
                except TypeError:
                    lp16 = tml_lsm(logits.view(M_, V), -1).view(B_, T_q, V)
                lp32 = F.log_softmax(logits.float(), dim=-1)
            else:
                xn = F.rms_norm(x, (D,), sharded["final_norm"], 1e-6).view(M_, D)
                logits = F.linear(xn, sharded["lm_head"]).view(B_, T_q, V)
                lp32 = F.log_softmax(logits.float(), dim=-1)
                lp16 = F.log_softmax(logits, dim=-1)

            return lp32, lp16, new_kv

        def sha_t(t: torch.Tensor) -> str:
            tc = t.detach().cpu().contiguous()
            b = tc.view(torch.uint16).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.view(torch.uint32).numpy().tobytes()
            return hashlib.sha256(b).hexdigest()

        def cmp_lp(ref32: torch.Tensor, got32: torch.Tensor, ref16: torch.Tensor, got16: torch.Tensor) -> dict[str, Any]:
            r32, g32 = ref32.contiguous(), got32.contiguous()
            r16, g16 = ref16.contiguous(), got16.contiguous()
            m32 = int((r32.view(torch.uint32) != g32.view(torch.uint32)).sum().item())
            m16 = int((r16.view(torch.uint16) != g16.view(torch.uint16)).sum().item())
            tot = int(r32.numel())
            dlp = (g32 - r32).abs()
            isr = (torch.exp(g32 - r32) - 1.0).abs()
            n_tok = r32.shape[0] if r32.ndim > 1 else 1
            ag_miss = int((r32.view(n_tok, -1).argmax(-1) != g32.view(n_tok, -1).argmax(-1)).sum().item())
            return {
                "fp32_bit_mismatches": m32,
                "bf16_bit_mismatches": m16,
                "total_elements": tot,
                "fp32_bit_flip_pct": round(100.0 * m32 / max(1, tot), 4),
                "bf16_bit_flip_pct": round(100.0 * m16 / max(1, tot), 4),
                "max_abs_delta_logprob": float(dlp.max().item()),
                "argmax_token_mismatches": ag_miss,
                "num_tokens_checked": n_tok,
                "argmax_divergence_pct": round(100.0 * ag_miss / max(1, n_tok), 3),
                "max_is_ratio_err": float(isr.max().item()),
                "mean_is_ratio_err": float(isr.mean().item()),
                "exact_bitwise_equal": (m32 == 0 and m16 == 0),
            }

        g_tok = torch.Generator(device="cpu").manual_seed(77777)
        toks_full = torch.randint(0, V, (max(BATCH_LIST_TP), 1), generator=g_tok, dtype=torch.long).to(device)

        tp_sweep: dict[str, Any] = {
            "tp": tp_size,
            "weight_sha256": weight_sha256,
            "p2p_oneshot_ready": bool(oneshot.p2p_ready) if oneshot else True,
            "stacks": {},
        }
        saved_slices: dict[str, dict[str, Any]] = {}

        for stack in ("stock", "tml", "ours"):
            stack_rows = []
            saved_slices[stack] = {}
            ref0_32, ref0_16, _ = forward_stack(toks_full[:1], stack)
            if rank == 0:
                saved_slices[stack]["B1_row0_f32"] = ref0_32[0, 0].cpu()
                saved_slices[stack]["B1_row0_bf16"] = ref0_16[0, 0].cpu()

            for B in BATCH_LIST_TP:
                xb = toks_full[:B]
                lp32, lp16, _ = forward_stack(xb, stack)
                idxs = sorted({0, B // 2, B - 1})
                s32, s16, b32, b16 = [], [], [], []
                for idx in idxs:
                    rf32, rf16, _ = forward_stack(toks_full[idx : idx + 1], stack)
                    s32.append(rf32[0, 0])
                    s16.append(rf16[0, 0])
                    b32.append(lp32[idx, 0])
                    b16.append(lp16[idx, 0])

                t_e = bench_eager(lambda xb=xb, stack=stack: forward_stack(xb, stack), warmup=3, reps=12)
                t_cg: dict[str, Any] = {"captured": False}
                if B in (1, 3, 8, 16, 37, 128):
                    t_cg = bench_cg(lambda xb=xb, stack=stack: forward_stack(xb, stack), warmup=3, reps=18)

                if rank == 0:
                    cmp_b = cmp_lp(torch.stack(s32), torch.stack(b32), torch.stack(s16), torch.stack(b16))
                    sha32 = sha_t(lp32[0, 0])
                    sha16 = sha_t(lp16[0, 0])
                    saved_slices[stack][f"B{B}_row0_f32"] = lp32[0, 0].cpu()
                    saved_slices[stack][f"B{B}_row0_bf16"] = lp16[0, 0].cpu()
                    if stack == "ours":
                        assert cmp_b["exact_bitwise_equal"], f"ours batch fail TP={tp_size} B={B}: {cmp_b}"

                    stack_rows.append(
                        {
                            "B": B,
                            "eager_ms": t_e["median_ms"],
                            "eager_iqr_ms": t_e["iqr_ms"],
                            "cudagraph_ms": t_cg.get("median_ms"),
                            "cudagraph_captured": bool(t_cg.get("captured")),
                            "batch_invariance_vs_B1_3slices": cmp_b,
                            "row0_fp32_sha256": sha32,
                            "row0_bf16_sha256": sha16,
                        }
                    )
                    print(
                        f"  [4L TP={tp_size} {stack:5s} B={B:4d}] "
                        f"eager={t_e['median_ms']:6.3f}ms | CG={t_cg.get('median_ms')!s:6s}ms | "
                        f"f32_miss={cmp_b['fp32_bit_mismatches']:5d} sha={sha32[:16]}",
                        flush=True,
                    )
            if rank == 0:
                tp_sweep["stacks"][stack] = stack_rows

        # 3. Cross-Fleet B200 SHA-256 Check on TP=2 Decode Rollout vs fresh Phase-A B200 ref!
        if tp_size == 2:
            g_pr = torch.Generator(device="cpu").manual_seed(20260832)
            prompts = torch.randint(0, V, (8, 16), generator=g_pr, dtype=torch.long).to(device)
            lp32, lp16, kv = forward_stack(prompts, "ours", kv_cache=None, pos_start=0)
            gen32, gen16, gen_ch = [], [], []
            c32, c16 = lp32[:, -1, :], lp16[:, -1, :]
            ntok = c32.argmax(dim=-1, keepdim=True)
            dist.broadcast(ntok, src=0, group=group)
            gen32.append(c32.cpu())
            gen16.append(c16.cpu())
            gen_ch.append(c32.gather(-1, ntok).squeeze(-1).cpu().numpy())
            for step in range(1, 32):
                lp32_s, lp16_s, kv = forward_stack(ntok, "ours", kv_cache=kv, pos_start=16 + step - 1)
                c32, c16 = lp32_s[:, 0, :], lp16_s[:, 0, :]
                ntok = c32.argmax(dim=-1, keepdim=True)
                dist.broadcast(ntok, src=0, group=group)
                gen32.append(c32.cpu())
                gen16.append(c16.cpu())
                gen_ch.append(c32.gather(-1, ntok).squeeze(-1).cpu().numpy())
            if rank == 0:
                b200_ref = json.loads(b200_ref_json)
                ch_sha = sha_t(torch.from_numpy(np.stack(gen_ch, axis=1)))
                f32_sha = sha_t(torch.stack(gen32, dim=1))
                f16_sha = sha_t(torch.stack(gen16, dim=1))
                chk = {
                    "h100_oneshot_chosen_sha256": ch_sha,
                    "b200_ref_chosen_sha256": b200_ref["b200_ref_chosen_sha256"],
                    "chosen_sha256_exact_match": ch_sha == b200_ref["b200_ref_chosen_sha256"],
                    "h100_oneshot_full_fp32_sha256": f32_sha,
                    "b200_ref_full_fp32_sha256": b200_ref["b200_ref_full_fp32_sha256"],
                    "full_fp32_sha256_exact_match": f32_sha == b200_ref["b200_ref_full_fp32_sha256"],
                    "h100_oneshot_full_bf16_sha256": f16_sha,
                    "b200_ref_full_bf16_sha256": b200_ref["b200_ref_full_bf16_sha256"],
                    "full_bf16_sha256_exact_match": f16_sha == b200_ref["b200_ref_full_bf16_sha256"],
                }
                assert (
                    chk["chosen_sha256_exact_match"]
                    and chk["full_fp32_sha256_exact_match"]
                    and chk["full_bf16_sha256_exact_match"]
                ), f"B200 cross-fleet mismatch: {chk}"
                tp_sweep["b200_crossfleet_sha256_check"] = chk
                print(f"  [B200 CROSS-FLEET SHA CHECK] ALL 3 EXACT MATCH = True! ({ch_sha[:16]})", flush=True)

        if rank == 0:
            tp_sweep["allreduce_bench"] = ar_rows
            (out_dir / f"tp{tp_size}.json").write_text(json.dumps(tp_sweep, indent=2), encoding="utf-8")
            torch.save(saved_slices, out_dir / f"tp{tp_size}_slices.pt")
    finally:
        if oneshot is not None:
            oneshot.close()
        if tp_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


@app.function(gpu="H100:4", timeout=1800)
def run_4gpu_tp_suite(b200_ref_json: str) -> bytes:
    import torch
    import torch.multiprocessing as mp
    import triton

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import (
        MAX_ONESHOT_BYTES,
        ONESHOT_CROSSOVER_BYTES,
        compile_oneshot_library,
    )

    _ensure_tml_installed()
    props = torch.cuda.get_device_properties(0)
    arch = f"sm_{props.major}{props.minor}"
    compile_oneshot_library(arch=arch)

    out_dir = Path("/tmp/tp4_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    _tp4_worker(0, 1, 29711, str(out_dir), b200_ref_json)
    mp.spawn(_tp4_worker, args=(2, 29722, str(out_dir), b200_ref_json), nprocs=2, join=True)
    mp.spawn(_tp4_worker, args=(4, 29744, str(out_dir), b200_ref_json), nprocs=4, join=True)

    tp_jsons = {str(tp): json.loads((out_dir / f"tp{tp}.json").read_text(encoding="utf-8")) for tp in (1, 2, 4)}
    tp_slices = {tp: torch.load(out_dir / f"tp{tp}_slices.pt", weights_only=False) for tp in (1, 2, 4)}

    def sha_t(t: torch.Tensor) -> str:
        tc = t.detach().cpu().contiguous()
        b = tc.view(torch.uint16).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.view(torch.uint32).numpy().tobytes()
        return hashlib.sha256(b).hexdigest()

    cross_tp_matrix: dict[str, Any] = {}
    for stack in ("stock", "tml", "ours"):
        ref32 = tp_slices[1][stack]["B1_row0_f32"]
        ref16 = tp_slices[1][stack]["B1_row0_bf16"]
        rsha32, rsha16 = sha_t(ref32), sha_t(ref16)
        cells: dict[str, Any] = {}
        all_ok = True
        max_is = 0.0
        max_dlp = 0.0
        for tp in (1, 2, 4):
            for B in BATCH_LIST_TP:
                g32 = tp_slices[tp][stack][f"B{B}_row0_f32"]
                g16 = tp_slices[tp][stack][f"B{B}_row0_bf16"]
                m32 = int((ref32.view(torch.uint32) != g32.view(torch.uint32)).sum().item())
                m16 = int((ref16.view(torch.uint16) != g16.view(torch.uint16)).sum().item())
                tot = int(ref32.numel())
                dlp = float((g32 - ref32).abs().max().item())
                isr = float((torch.exp(g32 - ref32) - 1.0).abs().max().item())
                exact = m32 == 0 and m16 == 0
                cells[f"TP{tp}_B{B}"] = {
                    "fp32_bit_mismatches": m32,
                    "bf16_bit_mismatches": m16,
                    "total_elements": tot,
                    "max_abs_delta_logprob": dlp,
                    "max_is_ratio_err": isr,
                    "exact_bitwise_equal": exact,
                    "sha256_match_fp32": sha_t(g32) == rsha32,
                    "sha256_match_bf16": sha_t(g16) == rsha16,
                }
                if not exact:
                    all_ok = False
                max_is = max(max_is, isr)
                max_dlp = max(max_dlp, dlp)
        if stack == "ours":
            assert all_ok, "ours 24-cell TPxB parity failed!"
        cross_tp_matrix[stack] = {
            "ref_TP1_B1_fp32_sha256": rsha32,
            "ref_TP1_B1_bf16_sha256": rsha16,
            "all_24_TPxB_cells_exact_bitwise_equal": all_ok,
            "max_abs_delta_logprob_across_all_TPxB": max_dlp,
            "max_is_ratio_err_across_all_TPxB": max_is,
            "cells": cells,
        }

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": props.name,
        "compute_capability": arch,
        "num_gpus": torch.cuda.device_count(),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
        "oneshot_max_bytes": MAX_ONESHOT_BYTES,
        "oneshot_crossover_bytes": ONESHOT_CROSSOVER_BYTES,
        "weight_sha256": tp_jsons["1"]["weight_sha256"],
        "batch_list": BATCH_LIST_TP,
        "tp_results": tp_jsons,
        "cross_tp_x_batch_matrix": cross_tp_matrix,
        "b200_crossfleet_sha256_check": tp_jsons["2"]["b200_crossfleet_sha256_check"],
    }
    return json.dumps(summary, indent=2).encode("utf-8")


def _compute_b200_crossfleet_ref(dev) -> dict[str, Any]:
    """Compute fresh post-/simplify B200 TP=1 rollout SHA-256 reference for Phase B."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    from fleet_invariant_ops._prim_rn import _fadd_rn, _fdiv_rn, _fmul_rn, _fsqrt_rn, _fsub_rn
    from fleet_invariant_ops.collectives.tp_layers import _tp_slab_bfly_gemm

    @triton.jit
    def _rmsnorm_rn_kernel(x_ptr, w_ptr, out_ptr, stride_xm, stride_om, D, eps, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sq = tl.where(mask, _fmul_rn(x, x), -0.0)
        mean_sq = _fdiv_rn(tl.sum(sq, axis=0), tl.full((), D, dtype=tl.float32))
        inv_rms = _fdiv_rn(tl.full((), 1.0, dtype=tl.float32), _fsqrt_rn(_fadd_rn(mean_sq, eps)))
        y = _fmul_rn(_fmul_rn(x, inv_rms), w)
        tl.store(out_ptr + row * stride_om + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_rn_kernel(gate_ptr, up_ptr, out_ptr, n_elems, BLOCK_E: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < n_elems
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = _fdiv_rn(
            tl.full((BLOCK_E,), 1.0, dtype=tl.float32),
            _fadd_rn(tl.full((BLOCK_E,), 1.0, dtype=tl.float32), libdevice.exp(-g)),
        )
        tl.store(out_ptr + offs, _fmul_rn(_fmul_rn(g, sig), u).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rope_rn_kernel(
        x_ptr, cos_ptr, sin_ptr, out_ptr, pos_start, T_q,
        stride_xb, stride_xt, stride_xh, stride_cs_p, HALF_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_bt // T_q
        t = pid_bt % T_q
        pos = pos_start + t
        offs = tl.arange(0, HALF_D)
        base = b * stride_xb + t * stride_xt + h * stride_xh
        x0 = tl.load(x_ptr + base + offs).to(tl.float32)
        x1 = tl.load(x_ptr + base + HALF_D + offs).to(tl.float32)
        c = tl.load(cos_ptr + pos * stride_cs_p + offs)
        s = tl.load(sin_ptr + pos * stride_cs_p + offs)
        tl.store(out_ptr + base + offs, _fsub_rn(_fmul_rn(x0, c), _fmul_rn(x1, s)).to(tl.bfloat16))
        tl.store(out_ptr + base + HALF_D + offs, _fadd_rn(_fmul_rn(x0, s), _fmul_rn(x1, c)).to(tl.bfloat16))

    @triton.jit
    def _attn_rn_kernel(
        q_ptr, k_ptr, v_ptr, out_ptr, T_q, pos_start,
        stride_qb, stride_qt, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_ob, stride_ot, stride_oh,
        sm_scale, GQA_RATIO: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_KV: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        h_q = tl.program_id(1)
        b = pid_bt // T_q
        t_q = pid_bt % T_q
        q_pos = pos_start + t_q
        h_kv = h_q // GQA_RATIO
        offs_d = tl.arange(0, HEAD_DIM)
        offs_kv = tl.arange(0, BLOCK_KV)
        q_vec = tl.load(q_ptr + b * stride_qb + t_q * stride_qt + h_q * stride_qh + offs_d).to(tl.float32)
        k_base = k_ptr + b * stride_kb + h_kv * stride_kh
        v_base = v_ptr + b * stride_vb + h_kv * stride_vh
        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.full((), 0.0, dtype=tl.float32)
        acc = tl.full((HEAD_DIM,), -0.0, dtype=tl.float32)
        kv_len = q_pos + 1
        for ti in range(tl.cdiv(kv_len, BLOCK_KV)):
            k_idx = ti * BLOCK_KV + offs_kv
            k_mask = k_idx < kv_len
            k_t = tl.load(k_base + k_idx[:, None] * stride_kt + offs_d[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
            v_t = tl.load(v_base + k_idx[:, None] * stride_vt + offs_d[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
            scores = tl.where(k_mask, _fmul_rn(tl.sum(_fmul_rn(k_t, q_vec[None, :]), axis=1), sm_scale), -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.where(m_i == -float("inf"), 0.0, libdevice.exp(_fsub_rn(m_i, m_new)))
            p = tl.where(k_mask, libdevice.exp(_fsub_rn(scores, m_new)), 0.0)
            l_i = _fadd_rn(_fmul_rn(l_i, alpha), tl.sum(p, axis=0))
            acc = _fadd_rn(_fmul_rn(acc, alpha), tl.sum(_fmul_rn(p[:, None], v_t), axis=0))
            m_i = m_new
        tl.store(out_ptr + b * stride_ob + t_q * stride_ot + h_q * stride_oh + offs_d, _fdiv_rn(acc, l_i).to(tl.bfloat16))

    @triton.jit
    def _lsm_rn_kernel(x_ptr, out_f32_ptr, out_bf16_ptr, stride_xm, stride_om, V, BLOCK_V: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=0)
        ex = tl.where(mask, libdevice.exp(_fsub_rn(x, m)), -0.0)
        lse = _fadd_rn(m, libdevice.log(tl.sum(ex, axis=0)))
        lp = _fsub_rn(x, lse)
        tl.store(out_f32_ptr + row * stride_om + offs, lp, mask=mask)
        tl.store(out_bf16_ptr + row * stride_om + offs, lp.to(tl.bfloat16), mask=mask)

    D, FFN, H_q, H_kv, V = 4096, 14336, 32, 8, 32000
    head_dim = D // H_q
    kv_dim = H_kv * head_dim
    gqa = H_q // H_kv
    g_w = torch.Generator(device="cpu").manual_seed(20261128)
    w_hash = hashlib.sha256()

    def _w(sh: tuple[int, ...], std: float) -> torch.Tensor:
        t = (torch.randn(sh, generator=g_w, dtype=torch.float32) * std).to(torch.bfloat16).contiguous()
        w_hash.update(t.view(torch.uint16).numpy().tobytes())
        return t

    def _nm(dim: int) -> torch.Tensor:
        t = (1.0 + 0.05 * torch.randn((dim,), generator=g_w, dtype=torch.float32)).to(torch.bfloat16).contiguous()
        w_hash.update(t.view(torch.uint16).numpy().tobytes())
        return t

    embed = _w((V, D), 0.05).to(dev)
    fnorm = _nm(D).to(dev)
    lm_head = _w((V, D), 1.0 / math.sqrt(D)).to(dev)
    layers = [
        {
            "norm1": _nm(D).to(dev),
            "wq": _w((D, D), 1.0 / math.sqrt(D)).to(dev),
            "wk": _w((kv_dim, D), 1.0 / math.sqrt(D)).to(dev),
            "wv": _w((kv_dim, D), 1.0 / math.sqrt(D)).to(dev),
            "wo": _w((D, D), 1.0 / math.sqrt(D)).to(dev),
            "norm2": _nm(D).to(dev),
            "wgate": _w((FFN, D), 1.0 / math.sqrt(D)).to(dev),
            "wup": _w((FFN, D), 1.0 / math.sqrt(D)).to(dev),
            "wdown": _w((D, FFN), 1.0 / math.sqrt(FFN)).to(dev),
        }
        for _ in range(4)
    ]
    weight_sha256 = w_hash.hexdigest()

    pos_arr = np.arange(256, dtype=np.float64)[:, None]
    freqs = 1.0 / (500000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))[None, :]
    cos_gpu = torch.from_numpy(np.cos(pos_arr * freqs).astype(np.float32)).to(dev).contiguous()
    sin_gpu = torch.from_numpy(np.sin(pos_arr * freqs).astype(np.float32)).to(dev).contiguous()

    def _rn_rmsnorm(x_t: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
        orig = x_t.shape
        x2 = x_t.contiguous().view(-1, D)
        out = torch.empty_like(x2)
        _rmsnorm_rn_kernel[(x2.shape[0],)](x2, w_t, out, x2.stride(0), out.stride(0), D, 1e-6, BLOCK_D=4096, num_warps=8)
        return out.view(orig)

    def _rn_rope(x_t: torch.Tensor, pos_start: int) -> torch.Tensor:
        B_, T_, H_, _ = x_t.shape
        xc = x_t.contiguous()
        out = torch.empty_like(xc)
        _rope_rn_kernel[(B_ * T_, H_)](
            xc, cos_gpu, sin_gpu, out, pos_start, T_,
            xc.stride(0), xc.stride(1), xc.stride(2), cos_gpu.stride(0), HALF_D=64, num_warps=2,
        )
        return out

    def _rn_swiglu(g_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(g_t)
        n_el = g_t.numel()
        _swiglu_rn_kernel[(triton.cdiv(n_el, 1024),)](g_t.view(-1), u_t.view(-1), out.view(-1), n_el, BLOCK_E=1024, num_warps=4)
        return out

    def _rn_attn(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor, pos_start: int) -> torch.Tensor:
        B_, T_, H_, _ = q_t.shape
        qc, kc, vc = q_t.contiguous(), k_t.contiguous(), v_t.contiguous()
        out = torch.empty_like(qc)
        _attn_rn_kernel[(B_ * T_, H_)](
            qc, kc, vc, out, T_, pos_start,
            qc.stride(0), qc.stride(1), qc.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            float(1.0 / math.sqrt(head_dim)), GQA_RATIO=gqa, HEAD_DIM=head_dim, BLOCK_KV=32, num_warps=4,
        )
        return out

    def _rn_lsm(logits_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig = logits_t.shape
        x2 = logits_t.contiguous().view(-1, V)
        M_ = x2.shape[0]
        o32 = torch.empty((M_, V), device=dev, dtype=torch.float32)
        o16 = torch.empty((M_, V), device=dev, dtype=torch.bfloat16)
        _lsm_rn_kernel[(M_,)](x2, o32, o16, x2.stride(0), o32.stride(0), V, BLOCK_V=32768, num_warps=16)
        return o32.view(orig), o16.view(orig)

    def forward_ours(token_ids: torch.Tensor, kv_cache=None, pos_start: int = 0):
        B_, T_q = token_ids.shape
        M_ = B_ * T_q
        x = F.embedding(token_ids, embed)
        new_kv = []
        for li, lw in enumerate(layers):
            h2 = _rn_rmsnorm(x, lw["norm1"]).view(M_, D)
            q = _tp_slab_bfly_gemm(h2, lw["wq"], 1, torch.bfloat16).view(B_, T_q, H_q, head_dim)
            k = _tp_slab_bfly_gemm(h2, lw["wk"], 1, torch.bfloat16).view(B_, T_q, H_kv, head_dim)
            v = _tp_slab_bfly_gemm(h2, lw["wv"], 1, torch.bfloat16).view(B_, T_q, H_kv, head_dim)
            q = _rn_rope(q, pos_start)
            k = _rn_rope(k, pos_start)
            if kv_cache is not None:
                k_full = torch.cat([kv_cache[li][0], k], dim=1)
                v_full = torch.cat([kv_cache[li][1], v], dim=1)
            else:
                k_full, v_full = k, v
            new_kv.append((k_full, v_full))
            attn_out = _rn_attn(q, k_full, v_full, pos_start).reshape(M_, H_q * head_dim)
            o_full = _tp_slab_bfly_gemm(attn_out, lw["wo"], 8, torch.bfloat16)
            x = x + o_full.view(B_, T_q, D)

            h2 = _rn_rmsnorm(x, lw["norm2"]).view(M_, D)
            gate = _tp_slab_bfly_gemm(h2, lw["wgate"], 1, torch.bfloat16)
            up = _tp_slab_bfly_gemm(h2, lw["wup"], 1, torch.bfloat16)
            ffn_act = _rn_swiglu(gate, up)
            d_full = _tp_slab_bfly_gemm(ffn_act, lw["wdown"], 8, torch.bfloat16)
            x = x + d_full.view(B_, T_q, D)

        xn = _rn_rmsnorm(x, fnorm).view(M_, D)
        logits = _tp_slab_bfly_gemm(xn, lm_head, 1, torch.bfloat16).view(B_, T_q, V)
        lp32, lp16 = _rn_lsm(logits)
        return lp32, lp16, new_kv

    def sha_t(t: torch.Tensor) -> str:
        tc = t.detach().cpu().contiguous()
        b = tc.view(torch.uint16).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.view(torch.uint32).numpy().tobytes()
        return hashlib.sha256(b).hexdigest()

    g_pr = torch.Generator(device="cpu").manual_seed(20260832)
    prompts = torch.randint(0, V, (8, 16), generator=g_pr, dtype=torch.long).to(dev)
    lp32, lp16, kv = forward_ours(prompts, kv_cache=None, pos_start=0)
    gen32, gen16, gen_ch = [], [], []
    c32, c16 = lp32[:, -1, :], lp16[:, -1, :]
    ntok = c32.argmax(dim=-1, keepdim=True)
    gen32.append(c32.cpu())
    gen16.append(c16.cpu())
    gen_ch.append(c32.gather(-1, ntok).squeeze(-1).cpu().numpy())
    for step in range(1, 32):
        lp32_s, lp16_s, kv = forward_ours(ntok, kv_cache=kv, pos_start=16 + step - 1)
        c32, c16 = lp32_s[:, 0, :], lp16_s[:, 0, :]
        ntok = c32.argmax(dim=-1, keepdim=True)
        gen32.append(c32.cpu())
        gen16.append(c16.cpu())
        gen_ch.append(c32.gather(-1, ntok).squeeze(-1).cpu().numpy())

    ref = {
        "weight_sha256": weight_sha256,
        "b200_ref_chosen_sha256": sha_t(torch.from_numpy(np.stack(gen_ch, axis=1))),
        "b200_ref_full_fp32_sha256": sha_t(torch.stack(gen32, dim=1)),
        "b200_ref_full_bf16_sha256": sha_t(torch.stack(gen16, dim=1)),
    }
    torch.cuda.empty_cache()
    return ref



@app.function(image=image, gpu="B200", timeout=600)
def compute_b200_crossfleet_ref() -> str:
    import torch

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio

    dev = torch.device("cuda:0")
    fio.init_fleet_invariant_ops(dev)
    return json.dumps(_compute_b200_crossfleet_ref(dev), indent=2)


@app.local_entrypoint()
def main(b200_ref_file: str = "") -> None:
    t0 = time.perf_counter()
    if b200_ref_file and Path(b200_ref_file).exists():
        b200_ref_json = Path(b200_ref_file).read_text(encoding="utf-8")
    else:
        print("Computing B200 TP=1 cross-fleet reference SHA-256 on 1x B200...", flush=True)
        b200_ref_json = compute_b200_crossfleet_ref.remote()
    print("Phase B1: Running 4x H100 TP=1,2,4 One-Shot IPC + B200 Cross-Fleet Check (4 GPUs)...", flush=True)
    tp4_bytes = run_4gpu_tp_suite.remote(b200_ref_json)
    out_path = RESULTS_DIR / "h100_4gpu_tp_oneshot_results.json"
    out_path.write_bytes(tp4_bytes)
    d = json.loads(tp4_bytes.decode("utf-8"))
    for st, info in d["cross_tp_x_batch_matrix"].items():
        n_ok = sum(1 for c in info["cells"].values() if c["exact_bitwise_equal"])
        print(f"  stack={st:6s}: {n_ok}/{len(info['cells'])} exact | max_is_err={info['max_is_ratio_err_across_all_TPxB']}", flush=True)
    print("  B200 cross-fleet check:", d["b200_crossfleet_sha256_check"], flush=True)
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s!", flush=True)
