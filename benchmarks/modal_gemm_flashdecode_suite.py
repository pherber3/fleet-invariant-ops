#!/usr/bin/env python3
"""
Phase A (1x H100 + 1x B200 in Parallel = 2 GPUs):
  1. Full Cold-L2 (>= 3x L2 flush) Single-GPU GEMM (`mm`, `modern_2026_mm`, `linear`)
     and 280-cell (14 suites x 20 PARITY_BATCHES) Cross-Chip Parity across
     Stock PyTorch/cuBLAS, Upstream TML (`thinking-machines-lab/batch_invariant_ops`),
     and Ours (`fleet-invariant-ops`).
  2. Complete Head-to-Head Reductions vs. BOTH PyTorch AND TML (Eager + CUDAGraph):
     - `log_softmax` across V in {4096, 32000, 128256, 201024, 201088, 248320}
     - `softmax` across V in {4096, 32000, 128256}
     - `mean` across V in {4096, 32000}
     - `rmsnorm` at D = 4096 (recording BOTH TML `set_batch_invariant_mode(True)` fallthrough
       AND TML `tml_mean`-composed RMSNorm)
     - `swiglu` across D in {4096, 14336}
     across B in {1, 8, 32, 128, 256, 512, 2048, 4096}.
  3. BI-FlashDecode Attention Refresh (B=1 and B=8) comparing:
     - Stock SDPA (`F.scaled_dot_product_attention(..., enable_gqa=True)`)
     - TML Deterministic FlexAttention (`BLOCK_M=64, BLOCK_N=64, FORCE_USE_FLEX_ATTENTION=True`)
     - Ours BI-FlashDecode (`flashdecode_gqa_bi_forward`)
     across T_kv in {1024, 4096, 8192, 16384, 32768}, S_query in {1, 6}.
  4. On B200 only (0 extra GPUs!): compute the fresh post-/simplify `B200 TP=1`
     cross-fleet 4-layer Transformer rollout reference SHA-256 hashes (for Phase B's
     `h100_4gpu_tp_oneshot_results.json` cross-fleet parity check!).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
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

app = modal.App("fio-final-ops-phase-a", image=image)

PARITY_BATCHES = [1, 2, 3, 4, 7, 8, 16, 19, 32, 37, 64, 73, 128, 131, 256, 384, 512, 1000, 2048, 4096]
BENCH_BATCHES = [1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096]
RED_BATCHES = [1, 8, 32, 128, 256, 512, 2048, 4096]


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


def _run_phase_a_impl(tag: str) -> bytes:
    import torch
    import torch.nn.functional as F
    import triton
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    _ensure_tml_installed()
    import batch_invariant_ops as tml
    import batch_invariant_ops.batch_invariant_ops as tml_mod

    import fleet_invariant_ops as fio
    import fleet_invariant_ops.gemm as fio_gemm
    from fleet_invariant_ops.attention import (
        BatchInvariantFlashDecodeWorkspace,
        flashdecode_gqa_bi_forward,
    )

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    l2_bytes = getattr(props, "L2_cache_size", 64 * 1024 * 1024)
    flush_bytes = max(3 * l2_bytes, 256 * 1024 * 1024)
    flush_buf = torch.ones((flush_bytes // 4,), device=dev, dtype=torch.float32)

    init_meta = fio.init_fleet_invariant_ops(dev)
    print(
        f"[{tag}] Started on {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"L2={l2_bytes // (1024**2)} MiB, flush={flush_bytes // (1024**2)} MiB) | "
        f"atom={init_meta['silicon_probe']['dominant_atom_class']}",
        flush=True,
    )

    tml_mm = getattr(tml_mod, "matmul_persistent", None) or tml_mod.mm_batch_invariant
    tml_addmm = tml_mod.addmm_batch_invariant
    tml_lsm = tml_mod._log_softmax_batch_invariant
    tml_mean = tml_mod.mean_batch_invariant

    def _tml_lsm_call(t: torch.Tensor) -> torch.Tensor:
        try:
            return tml_lsm(t, -1, False)
        except TypeError:
            return tml_lsm(t, -1)

    def _tml_rmsnorm_composite(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        msq = tml_mean(tf * tf, [-1], True)
        return (tf * torch.rsqrt(msq + 1e-6)).to(torch.bfloat16) * w

    def seeded_bf16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(shape, generator=g, dtype=torch.float32).to(torch.bfloat16).contiguous().to(dev)

    def digest_16(t: torch.Tensor) -> str:
        raw = t.detach().contiguous().view(torch.uint16).cpu().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    def sha256_bf16(t: torch.Tensor) -> str:
        return hashlib.sha256(t.detach().contiguous().view(torch.uint16).cpu().numpy().tobytes()).hexdigest()

    def bench_cold_ms(fn, warmup: int = 6, reps: int = 19) -> dict[str, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ts: list[float] = []
        for _ in range(reps):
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
            "median_us": round(statistics.median(ts) * 1000.0, 3),
        }

    def bench_cg_ms(fn, warmup: int = 5, reps: int = 19) -> dict[str, float] | None:
        try:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for _ in range(warmup):
                    fn()
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                fn()
            torch.cuda.synchronize(dev)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize(dev)
            ts: list[float] = []
            for _ in range(reps):
                _ = flush_buf.sum()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                g.replay()
                e1.record()
                torch.cuda.synchronize(dev)
                ts.append(float(e0.elapsed_time(e1)))
            del g
            ts.sort()
            n = len(ts)
            return {
                "median_ms": round(statistics.median(ts), 5),
                "iqr_ms": round(ts[(3 * n) // 4] - ts[n // 4], 5),
                "median_us": round(statistics.median(ts) * 1000.0, 3),
            }
        except Exception:
            return None

    def eval_20_batches(fn, x_full: torch.Tensor) -> dict[str, Any]:
        solo_cache: dict[int, torch.Tensor] = {}

        def get_solo(idx: int) -> torch.Tensor:
            if idx not in solo_cache:
                solo_cache[idx] = fn(x_full[idx : idx + 1].contiguous()).contiguous().view(torch.uint16)[0].clone()
            return solo_cache[idx]

        tot_el = 0
        tot_miss = 0
        digests: dict[str, str] = {}
        for B in PARITY_BATCHES:
            out_b = fn(x_full[:B].contiguous()).contiguous().view(torch.uint16)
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

    # Measure sustained HBM copy GB/s and cuBLAS 4096 BF16 TFLOP/s
    copy_src = torch.ones((128 * 1024 * 1024,), device=dev, dtype=torch.float32)
    copy_dst = torch.empty_like(copy_src)
    t_cp = bench_cold_ms(lambda dst=copy_dst, src=copy_src: dst.copy_(src), warmup=4, reps=12)
    sustained_gbs = round((2.0 * copy_src.numel() * 4.0) / (t_cp["median_ms"] * 1e-3) / 1e9, 2)
    del copy_src, copy_dst

    # ==========================================================================
    # Part 1: 280-Cell Parity (14 suites x 20 PARITY_BATCHES) + Cold-L2 GEMMs
    # ==========================================================================
    suites_280: dict[str, dict[str, Any]] = {"mm": {}, "linear": {}, "reductions": {}}
    input_digests: dict[str, str] = {}
    bench_report: dict[str, Any] = {"mm": {}, "modern_2026_mm": {}, "linear": {}, "reductions": {}}

    mm_shapes = [
        ("4096x4096", 4096, 4096, 1001),
        ("4096x14336", 4096, 14336, 1002),
        ("nonaligned_K4128x4096", 4128, 4096, 1003),
        ("narrow_4096x512", 4096, 512, 1004),
        ("narrow_14336x1024", 14336, 1024, 1005),
    ]
    cublas_4096_tflops = 0.0
    for name, K, N, seed in mm_shapes:
        print(f"[{tag}] mm {name}...", flush=True)
        x = seeded_bf16((4096, K), seed)
        w = seeded_bf16((K, N), seed + 50)
        input_digests[f"mm_{name}"] = f"{digest_16(x)}_{digest_16(w)}"
        suites_280["mm"][name] = {
            "stock": eval_20_batches(lambda t, w=w: torch.mm(t, w), x),
            "tml": eval_20_batches(lambda t, w=w: tml_mm(t, w), x),
            "ours": eval_20_batches(lambda t, w=w: fio.batch_invariant_mm(t, w), x),
        }
        assert suites_280["mm"][name]["ours"]["strict_bitwise_pass"], f"mm parity fail on {name}"

        n_sl, _ = fio.canonical_slab_plan(K, N)
        rows = []
        for B in BENCH_BATCHES:
            xb = x[:B].contiguous()
            flops = 2.0 * B * N * K
            bytes_moved = 2.0 * (B * K + K * N + B * N)
            t_cb = bench_cold_ms(lambda xb=xb, w=w: torch.mm(xb, w))
            t_fio = bench_cold_ms(lambda xb=xb, w=w: fio.batch_invariant_mm(xb, w))
            t_tml = bench_cold_ms(lambda xb=xb, w=w: tml_mm(xb, w))
            cb_tf = round(flops / (t_cb["median_ms"] * 1e-3) / 1e12, 2)
            if name == "4096x4096" and B == 4096:
                cublas_4096_tflops = cb_tf
            gbs = round(bytes_moved / (t_fio["median_ms"] * 1e-3) / 1e9, 1)
            row = {
                "B": B,
                "K": K,
                "N": N,
                "n_slabs": n_sl,
                "cublas_ms": t_cb["median_ms"],
                "cublas_tflops": cb_tf,
                "fio_ms": t_fio["median_ms"],
                "fio_iqr_ms": t_fio["iqr_ms"],
                "fio_tflops": round(flops / (t_fio["median_ms"] * 1e-3) / 1e12, 2),
                "fio_gbs": gbs,
                "fio_vs_cublas_pct": round(100.0 * t_cb["median_ms"] / t_fio["median_ms"], 1),
                "fio_hbm_sol_pct": round(100.0 * gbs / max(1.0, sustained_gbs), 1),
                "tml_ms": t_tml["median_ms"],
                "tml_vs_cublas_pct": round(100.0 * t_cb["median_ms"] / t_tml["median_ms"], 1),
                "fio_speedup_vs_tml": round(t_tml["median_ms"] / t_fio["median_ms"], 3),
            }
            rows.append(row)
        print(
            f"  [{tag} mm {name}] B=1: {rows[0]['fio_vs_cublas_pct']}% cuBLAS ({rows[0]['fio_speedup_vs_tml']}x TML) | "
            f"B=4096: {rows[-1]['fio_vs_cublas_pct']}% cuBLAS ({rows[-1]['fio_tflops']} TF, {rows[-1]['fio_speedup_vs_tml']}x TML)",
            flush=True,
        )
        bench_report["mm"][name] = rows
        del x, w
        torch.cuda.empty_cache()

    modern_shapes = [
        ("inkling2_moe_gate_up_2304x2304", 2304, 2304, 1101),
        ("inkling2_moe_down_1152x2304", 1152, 2304, 1102),
        ("qwen35_mlp_gate_up_4096x24576", 4096, 24576, 1103),
        ("qwen35_mlp_down_12288x4096", 12288, 4096, 1104),
    ]
    for name, K, N, seed in modern_shapes:
        print(f"[{tag}] modern_2026_mm {name}...", flush=True)
        x = seeded_bf16((4096, K), seed)
        w = seeded_bf16((K, N), seed + 50)
        n_sl, _ = fio.canonical_slab_plan(K, N)
        p_cb = eval_20_batches(lambda t, w=w: torch.mm(t, w), x)
        p_fio = eval_20_batches(lambda t, w=w: fio.batch_invariant_mm(t, w), x)
        assert p_fio["strict_bitwise_pass"], f"Modern shape parity failed on {name}"
        rows = []
        for B in (1, 2, 4, 8, 16, 32, 64, 128, 512, 2048, 4096):
            xb = x[:B].contiguous()
            flops = 2.0 * B * N * K
            t_cb = bench_cold_ms(lambda xb=xb, w=w: torch.mm(xb, w))
            t_fio = bench_cold_ms(lambda xb=xb, w=w: fio.batch_invariant_mm(xb, w))
            t_tml = bench_cold_ms(lambda xb=xb, w=w: tml_mm(xb, w))
            rows.append(
                {
                    "B": B,
                    "K": K,
                    "N": N,
                    "n_slabs": n_sl,
                    "cublas_ms": t_cb["median_ms"],
                    "fio_ms": t_fio["median_ms"],
                    "fio_tflops": round(flops / (t_fio["median_ms"] * 1e-3) / 1e12, 2),
                    "fio_vs_cublas_pct": round(100.0 * t_cb["median_ms"] / t_fio["median_ms"], 1),
                    "tml_ms": t_tml["median_ms"],
                    "fio_speedup_vs_tml": round(t_tml["median_ms"] / t_fio["median_ms"], 3),
                }
            )
        bench_report["modern_2026_mm"][name] = {
            "cublas_bit_flips": p_cb["total_bit_mismatches"],
            "fio_bit_flips": p_fio["total_bit_mismatches"],
            "fio_sha256_B1": p_fio["sha256_by_B"]["1"],
            "fio_sha256_B4096": p_fio["sha256_by_B"]["4096"],
            "sweep": rows,
        }
        del x, w
        torch.cuda.empty_cache()

    lin_shapes = [
        ("linear_4096x4096", 4096, 4096, 2001),
        ("linear_14336x4096", 4096, 14336, 2002),
        ("linear_512x4096", 4096, 512, 2003),
    ]
    for name, K, N, seed in lin_shapes:
        print(f"[{tag}] linear {name}...", flush=True)
        x = seeded_bf16((4096, K), seed)
        w_nk = seeded_bf16((N, K), seed + 50)
        bias = seeded_bf16((N,), seed + 99)
        input_digests[name] = f"{digest_16(x)}_{digest_16(w_nk)}_{digest_16(bias)}"
        suites_280["linear"][name] = {
            "stock": eval_20_batches(lambda t, w_nk=w_nk, bias=bias: F.linear(t, w_nk, bias), x),
            "tml": eval_20_batches(lambda t, w_nk=w_nk, bias=bias: tml_addmm(bias, t, w_nk.t()), x),
            "ours": eval_20_batches(lambda t, w_nk=w_nk, bias=bias: fio.batch_invariant_linear(t, w_nk, bias), x),
        }
        assert suites_280["linear"][name]["ours"]["strict_bitwise_pass"], f"linear parity fail on {name}"

        n_sl, _ = fio.canonical_slab_plan(K, N)
        rows = []
        for B in BENCH_BATCHES:
            xb = x[:B].contiguous()
            flops = 2.0 * B * N * K
            t_cb = bench_cold_ms(lambda xb=xb, w_nk=w_nk, bias=bias: F.linear(xb, w_nk, bias))
            t_fio = bench_cold_ms(lambda xb=xb, w_nk=w_nk, bias=bias: fio.batch_invariant_linear(xb, w_nk, bias))
            t_tml = bench_cold_ms(lambda xb=xb, w_nk=w_nk, bias=bias: tml_addmm(bias, xb, w_nk.t()))
            rows.append(
                {
                    "B": B,
                    "K": K,
                    "N": N,
                    "n_slabs": n_sl,
                    "cublas_linear_ms": t_cb["median_ms"],
                    "fio_linear_ms": t_fio["median_ms"],
                    "fio_tflops": round(flops / (t_fio["median_ms"] * 1e-3) / 1e12, 2),
                    "fio_vs_cublas_pct": round(100.0 * t_cb["median_ms"] / t_fio["median_ms"], 1),
                    "tml_linear_ms": t_tml["median_ms"],
                    "fio_speedup_vs_tml": round(t_tml["median_ms"] / t_fio["median_ms"], 3),
                }
            )
        bench_report["linear"][name] = rows
        del x, w_nk, bias
        torch.cuda.empty_cache()

    # ==========================================================================
    # Part 2: Complete Head-to-Head Reductions vs. BOTH PyTorch AND TML
    #   (Eager + CUDAGraph across log_softmax, softmax, mean, rmsnorm, swiglu)
    # ==========================================================================
    tml_overrides_meta = {
        "overridden_aten_ops": ["aten::mm", "aten::addmm", "aten::_log_softmax", "aten::mean.dim"],
        "not_overridden_ops": ["aten::rms_norm", "aten::_softmax", "aten::bmm", "swiglu", "scaled_dot_product_attention"],
        "attention_block_size_helper": str(tml.get_batch_invariant_attention_block_size()),
        "enable_batch_invariant_mode_source": inspect.getsource(tml_mod.enable_batch_invariant_mode),
    }

    # The 6 canonical reduction suites in suites_280 (exact same seeds/names for 280/280 cross-chip parity)
    # Plus additional vocab sizes & ops (log_softmax V=201024/201088/248320, softmax, swiglu)
    all_red_specs = [
        # Columns: key, kind, V, seed, in_280, tml_overrides_op
        ("log_softmax_V4096", "lsm", 4096, 3001, True, True),
        ("mean_V4096", "mean", 4096, 3002, True, True),
        ("rmsnorm_D4096", "rms", 4096, 3003, True, False),
        ("log_softmax_V32000", "lsm", 32000, 3004, True, True),
        ("mean_V32000", "mean", 32000, 3005, True, True),
        ("log_softmax_V128256", "lsm", 128256, 3006, True, True),
        ("log_softmax_V201024_inkling", "lsm", 201024, 3007, False, True),
        ("log_softmax_V201088", "lsm", 201088, 3009, False, True),
        ("log_softmax_V248320_qwen35", "lsm", 248320, 3008, False, True),
        ("softmax_V4096", "softmax", 4096, 3301, False, False),
        ("softmax_V32000", "softmax", 32000, 3302, False, False),
        ("softmax_V128256", "softmax", 128256, 3303, False, False),
        ("swiglu_D4096", "swiglu", 4096, 3401, False, False),
        ("swiglu_D14336", "swiglu", 14336, 3402, False, False),
    ]

    extra_red_parity: dict[str, Any] = {}

    for name, kind, V, seed, in_280, tml_ov in all_red_specs:
        print(f"[{tag}] reduction {name} (kind={kind}, V={V})...", flush=True)
        in_cols = 2 * V if kind == "swiglu" else V
        x = seeded_bf16((4096, in_cols), seed)
        w_r = seeded_bf16((V,), seed + 77) if kind == "rms" else None

        if in_280:
            input_digests[name] = f"{digest_16(x)}_{digest_16(w_r)}" if w_r is not None else digest_16(x)

        if kind == "lsm":
            def fn_stock(t):
                return F.log_softmax(t, dim=-1)

            fn_tml = _tml_lsm_call

            def fn_ours(t):
                return fio.batch_invariant_log_softmax(t, dim=-1)
        elif kind == "softmax":
            def fn_stock(t):
                return F.softmax(t, dim=-1)

            def fn_tml(t):
                return F.softmax(t, dim=-1)

            def fn_ours(t):
                return fio.batch_invariant_softmax(t, dim=-1)
        elif kind == "mean":
            def fn_stock(t):
                return torch.mean(t, dim=-1)

            def fn_tml(t):
                return tml_mean(t, [-1], False)

            def fn_ours(t):
                return fio.batch_invariant_mean(t, dim=-1)
        elif kind == "rms":
            assert w_r is not None

            def fn_stock(t, w_r=w_r, V=V):
                return F.rms_norm(t, (V,), w_r, 1e-6)

            def fn_tml(t, w_r=w_r):
                return _tml_rmsnorm_composite(t, w_r)

            def fn_ours(t, w_r=w_r):
                return fio.batch_invariant_rmsnorm(t, w_r, eps=1e-6)
        else:  # swiglu
            def fn_stock(t, V=V):
                return F.silu(t[..., :V]) * t[..., V:]

            def fn_tml(t, V=V):
                return F.silu(t[..., :V]) * t[..., V:]

            fn_ours = fio.batch_invariant_swiglu

        if tml_ov or kind == "rms":
            p_stock = eval_20_batches(fn_stock, x)
            p_tml = eval_20_batches(fn_tml, x)
            p_ours = eval_20_batches(fn_ours, x)
        else:
            p_stock = eval_20_batches(fn_stock, x)
            with tml.set_batch_invariant_mode(True):
                p_tml = eval_20_batches(fn_tml, x)
            p_ours = eval_20_batches(fn_ours, x)

        assert p_ours["strict_bitwise_pass"], f"reduction parity fail on {name}"
        if in_280:
            suites_280["reductions"][name] = {"stock": p_stock, "tml": p_tml, "ours": p_ours}
        else:
            extra_red_parity[name] = {
                "stock_bit_mismatches": p_stock["total_bit_mismatches"],
                "tml_bit_mismatches": p_tml["total_bit_mismatches"],
                "ours_bit_mismatches": p_ours["total_bit_mismatches"],
                "ours_sha256_B1": p_ours["sha256_by_B"]["1"],
                "ours_sha256_B4096": p_ours["sha256_by_B"]["4096"],
                "tml_sha256_B1": p_tml["sha256_by_B"]["1"],
                "tml_sha256_B4096": p_tml["sha256_by_B"]["4096"],
            }

        rows = []
        for B in RED_BATCHES:
            xb = x[:B].contiguous()
            t_pt = bench_cold_ms(lambda xb=xb, fn=fn_stock: fn(xb))
            t_pt_cg = bench_cg_ms(lambda xb=xb, fn=fn_stock: fn(xb))
            t_fio = bench_cold_ms(lambda xb=xb, fn=fn_ours: fn(xb))
            t_fio_cg = bench_cg_ms(lambda xb=xb, fn=fn_ours: fn(xb))

            if tml_ov:
                t_tml = bench_cold_ms(lambda xb=xb, fn=fn_tml: fn(xb))
                t_tml_cg = bench_cg_ms(lambda xb=xb, fn=fn_tml: fn(xb))
                sha_tml = sha256_bf16(fn_tml(xb)[:1])
            else:
                with tml.set_batch_invariant_mode(True):
                    if kind == "rms":
                        # Measure BOTH fallthrough F.rms_norm under TML mode AND TML composite mean-based RMSNorm
                        t_tml = bench_cold_ms(lambda xb=xb, w_r=w_r, V=V: F.rms_norm(xb, (V,), w_r, 1e-6))
                        t_tml_cg = bench_cg_ms(lambda xb=xb, w_r=w_r, V=V: F.rms_norm(xb, (V,), w_r, 1e-6))
                        sha_tml = sha256_bf16(F.rms_norm(xb, (V,), w_r, 1e-6)[:1])
                    else:
                        t_tml = bench_cold_ms(lambda xb=xb, fn=fn_tml: fn(xb))
                        t_tml_cg = bench_cg_ms(lambda xb=xb, fn=fn_tml: fn(xb))
                        sha_tml = sha256_bf16(fn_tml(xb)[:1])

            row: dict[str, Any] = {
                "B": B,
                "V": V,
                "tml_overrides_op": tml_ov,
                "pytorch_ms": t_pt["median_ms"],
                "tml_ms": t_tml["median_ms"],
                "fio_ms": t_fio["median_ms"],
                "fio_vs_pytorch_pct": round(100.0 * t_pt["median_ms"] / t_fio["median_ms"], 1),
                "fio_speedup_vs_tml": round(t_tml["median_ms"] / t_fio["median_ms"], 3),
                "tml_vs_pytorch_pct": round(100.0 * t_pt["median_ms"] / t_tml["median_ms"], 1),
                "stock_eager_us": t_pt["median_us"],
                "tml_eager_us": t_tml["median_us"],
                "ours_eager_us": t_fio["median_us"],
                "stock_cg_us": t_pt_cg["median_us"] if t_pt_cg else None,
                "tml_cg_us": t_tml_cg["median_us"] if t_tml_cg else None,
                "ours_cg_us": t_fio_cg["median_us"] if t_fio_cg else None,
                "ours_vs_stock_cg_pct": (
                    round(100.0 * t_pt_cg["median_us"] / t_fio_cg["median_us"], 1)
                    if (t_pt_cg and t_fio_cg)
                    else None
                ),
                "ours_vs_tml_cg_x": (
                    round(t_tml_cg["median_us"] / t_fio_cg["median_us"], 3)
                    if (t_tml_cg and t_fio_cg)
                    else None
                ),
                "sha256_stock": sha256_bf16(fn_stock(xb)[:1]),
                "sha256_tml": sha_tml,
                "sha256_ours": sha256_bf16(fn_ours(xb)[:1]),
            }
            if kind == "rms":
                t_tml_comp = bench_cold_ms(lambda xb=xb, fn=fn_tml: fn(xb))
                t_tml_comp_cg = bench_cg_ms(lambda xb=xb, fn=fn_tml: fn(xb))
                row["tml_composite_mean_ms"] = t_tml_comp["median_ms"]
                row["tml_composite_mean_eager_us"] = t_tml_comp["median_us"]
                row["tml_composite_mean_cg_us"] = t_tml_comp_cg["median_us"] if t_tml_comp_cg else None
                row["fio_speedup_vs_tml_composite"] = round(t_tml_comp["median_ms"] / t_fio["median_ms"], 3)
                row["tml_note"] = "TML does not override aten::rms_norm (falls through to PyTorch); composite uses tml.mean"
            elif not tml_ov:
                row["tml_note"] = f"TML does not override {kind} (falls through to stock PyTorch)"
            rows.append(row)

        print(
            f"  [{tag} {name}] B=1: PT={rows[0]['stock_eager_us']}us TML={rows[0]['tml_eager_us']}us Ours={rows[0]['ours_eager_us']}us | "
            f"B=4096: PT={rows[-1]['stock_eager_us']}us TML={rows[-1]['tml_eager_us']}us Ours={rows[-1]['ours_eager_us']}us "
            f"({rows[-1]['fio_speedup_vs_tml']}x TML)",
            flush=True,
        )
        bench_report["reductions"][name] = rows
        del x, w_r
        torch.cuda.empty_cache()

    # ==========================================================================
    # Part 3: BI-FlashDecode Attention Refresh (B=1 and B=8)
    #   Stock SDPA vs. TML Deterministic FlexAttention vs. Ours BI-FlashDecode
    # ==========================================================================
    H_q, H_kv, D_h = 32, 8, 128
    G = H_q // H_kv
    T_KVS = [(1024, 16), (4096, 32), (8192, 32), (16384, 32), (32768, 32)]
    flex_kopts = {"BLOCK_M": 64, "BLOCK_N": 64, "FORCE_USE_FLEX_ATTENTION": True}

    attn_by_B: dict[int, list[dict[str, Any]]] = {}
    for B_attn in (1, 8):
        attn_rows: list[dict[str, Any]] = []
        for T_kv, n_splits in T_KVS:
            print(f"[{tag}] attention B={B_attn} T_kv={T_kv}...", flush=True)
            torch._dynamo.reset()
            flex_compiled = torch.compile(flex_attention)

            q6 = seeded_bf16((B_attn, H_q, 6, D_h), 5001 + T_kv)
            k = seeded_bf16((B_attn, H_kv, T_kv, D_h), 6001 + T_kv)
            v = seeded_bf16((B_attn, H_kv, T_kv, D_h), 7001 + T_kv)
            q1 = q6[:, :, 5:6, :].contiguous()
            q_pos_6 = torch.arange(T_kv - 6, T_kv, device=dev, dtype=torch.int64)
            q_pos_1 = q_pos_6[5:6].contiguous()

            n_pages = T_kv // 64
            ws6 = BatchInvariantFlashDecodeWorkspace(
                H_kv, G, 6, D_h, n_splits=n_splits, n_pages_pref=n_pages, device=dev, B=B_attn, alloc_page_lse=False
            )
            ws1 = BatchInvariantFlashDecodeWorkspace(
                H_kv, G, 1, D_h, n_splits=n_splits, n_pages_pref=n_pages, device=dev, B=B_attn, alloc_page_lse=False
            )

            causal_mask_6 = torch.arange(T_kv, device=dev)[None, :] <= q_pos_6[:, None]
            offset_6 = T_kv - 6

            def mask_mod_6(b, h, q_idx, kv_idx, off=offset_6):
                return kv_idx <= (off + q_idx)

            bm_6 = create_block_mask(
                mask_mod_6, B=None, H=None, Q_LEN=6, KV_LEN=T_kv, BLOCK_SIZE=(64, 64), device=dev
            )

            sdpa_o1 = F.scaled_dot_product_attention(q1, k, v, is_causal=False, enable_gqa=True)
            sdpa_o6 = F.scaled_dot_product_attention(q6, k, v, attn_mask=causal_mask_6, enable_gqa=True)
            sdpa_flips = int((sdpa_o1.view(torch.uint16) != sdpa_o6[:, :, 5:6, :].view(torch.uint16)).sum().item())

            tml_o1 = flex_compiled(q1, k, v, block_mask=None, enable_gqa=True, kernel_options=flex_kopts)
            tml_o6 = flex_compiled(q6, k, v, block_mask=bm_6, enable_gqa=True, kernel_options=flex_kopts)
            tml_flips = int((tml_o1.view(torch.uint16) != tml_o6[:, :, 5:6, :].view(torch.uint16)).sum().item())

            ours_o1, _ = flashdecode_gqa_bi_forward(q1, k, v, q_pos_1, ws1, export_pagelse=False)
            ours_o6, _ = flashdecode_gqa_bi_forward(q6, k, v, q_pos_6, ws6, export_pagelse=False)
            # Check ALL 6 query slots S=1 vs S=6 on BI-FlashDecode!
            bi_flips = 0
            for s_i in range(6):
                o_si, _ = flashdecode_gqa_bi_forward(
                    q6[:, :, s_i : s_i + 1, :].contiguous(), k, v, q_pos_6[s_i : s_i + 1], ws1, export_pagelse=False
                )
                bi_flips += int((o_si.view(torch.uint16) != ours_o6[:, :, s_i : s_i + 1, :].view(torch.uint16)).sum().item())
            assert bi_flips == 0, f"BI-FlashDecode S=1 vs S=6 mismatch B={B_attn} T={T_kv}: {bi_flips}"

            b1_vs_b8: dict[str, int] = {}
            if B_attn == 8:
                ws1_b1 = BatchInvariantFlashDecodeWorkspace(
                    H_kv, G, 1, D_h, n_splits=n_splits, n_pages_pref=n_pages, device=dev, B=1, alloc_page_lse=False
                )
                o1_b1, _ = flashdecode_gqa_bi_forward(
                    q1[:1].contiguous(), k[:1].contiguous(), v[:1].contiguous(), q_pos_1, ws1_b1, export_pagelse=False
                )
                s1_b1 = F.scaled_dot_product_attention(
                    q1[:1].contiguous(), k[:1].contiguous(), v[:1].contiguous(), is_causal=False, enable_gqa=True
                )
                t1_b1 = flex_compiled(
                    q1[:1].contiguous(), k[:1].contiguous(), v[:1].contiguous(),
                    block_mask=None, enable_gqa=True, kernel_options=flex_kopts,
                )
                b1_vs_b8 = {
                    "sdpa_b1_vs_b8_flips": int((s1_b1.view(torch.uint16) != sdpa_o1[:1].view(torch.uint16)).sum().item()),
                    "tml_b1_vs_b8_flips": int((t1_b1.view(torch.uint16) != tml_o1[:1].view(torch.uint16)).sum().item()),
                    "ours_b1_vs_b8_flips": int((o1_b1.view(torch.uint16) != ours_o1[:1].view(torch.uint16)).sum().item()),
                }
                assert b1_vs_b8["ours_b1_vs_b8_flips"] == 0, f"BI-FlashDecode B=1 vs B=8 mismatch: {b1_vs_b8}"

            max_err_ours_s1 = round(float((ours_o1.float() - sdpa_o1.float()).abs().max().item()), 5)
            max_err_tml_s1 = round(float((tml_o1.float() - sdpa_o1.float()).abs().max().item()), 5)
            max_err_ours_s6 = round(float((ours_o6.float() - sdpa_o6.float()).abs().max().item()), 5)
            max_err_tml_s6 = round(float((tml_o6.float() - sdpa_o6.float()).abs().max().item()), 5)

            kv_bytes = B_attn * H_kv * T_kv * D_h * 2 * 2

            for S_cur, qq, qp, ws_cur, bm_cur, mask_cur, s_out, t_out, o_out in [
                (1, q1, q_pos_1, ws1, None, None, sdpa_o1, tml_o1, ours_o1),
                (6, q6, q_pos_6, ws6, bm_6, causal_mask_6, sdpa_o6, tml_o6, ours_o6),
            ]:
                if S_cur == 1:
                    def fn_sdpa(qq=qq, k=k, v=v):
                        return F.scaled_dot_product_attention(qq, k, v, is_causal=False, enable_gqa=True)
                else:
                    def fn_sdpa(qq=qq, k=k, v=v, m=mask_cur):
                        return F.scaled_dot_product_attention(qq, k, v, attn_mask=m, enable_gqa=True)

                def fn_tml_a(qq=qq, k=k, v=v, bm=bm_cur, fc=flex_compiled):
                    return fc(qq, k, v, block_mask=bm, enable_gqa=True, kernel_options=flex_kopts)

                def fn_ours_a(qq=qq, k=k, v=v, qp=qp, ws=ws_cur):
                    return flashdecode_gqa_bi_forward(qq, k, v, qp, ws, export_pagelse=False)

                t_sdpa_e = bench_cold_ms(fn_sdpa)
                t_sdpa_cg = bench_cg_ms(fn_sdpa)
                t_tml_e = bench_cold_ms(fn_tml_a)
                t_tml_cg = bench_cg_ms(fn_tml_a)
                t_bi_e = bench_cold_ms(fn_ours_a)
                t_bi_cg = bench_cg_ms(fn_ours_a)

                sdpa_cg_ms = t_sdpa_cg["median_ms"] if t_sdpa_cg else t_sdpa_e["median_ms"]
                tml_cg_ms = t_tml_cg["median_ms"] if t_tml_cg else t_tml_e["median_ms"]
                bi_cg_ms = t_bi_cg["median_ms"] if t_bi_cg else t_bi_e["median_ms"]

                row_a = {
                    "B": B_attn,
                    "T_kv": T_kv,
                    "S_query": S_cur,
                    "n_splits": n_splits,
                    "bi_s1_vs_s6_bit_flips": bi_flips,
                    "sdpa_s1_vs_s6_bit_flips": sdpa_flips,
                    "tml_s1_vs_s6_bit_flips": tml_flips,
                    **b1_vs_b8,
                    "max_abs_err_ours_vs_sdpa_s1": max_err_ours_s1,
                    "max_abs_err_tml_vs_sdpa_s1": max_err_tml_s1,
                    "max_abs_err_ours_vs_sdpa_s6": max_err_ours_s6,
                    "max_abs_err_tml_vs_sdpa_s6": max_err_tml_s6,
                    "sdpa_eager_ms": t_sdpa_e["median_ms"],
                    "tml_eager_ms": t_tml_e["median_ms"],
                    "bi_eager_ms": t_bi_e["median_ms"],
                    "sdpa_cudagraph_ms": sdpa_cg_ms,
                    "tml_cudagraph_ms": tml_cg_ms,
                    "bi_cudagraph_ms": bi_cg_ms,
                    "sdpa_cg_us": round(sdpa_cg_ms * 1000.0, 3),
                    "tml_cg_us": round(tml_cg_ms * 1000.0, 3),
                    "bi_cg_us": round(bi_cg_ms * 1000.0, 3),
                    "bi_vs_sdpa_cudagraph_pct": round(100.0 * sdpa_cg_ms / bi_cg_ms, 1),
                    "bi_speedup_vs_sdpa_cudagraph_x": round(sdpa_cg_ms / bi_cg_ms, 3),
                    "bi_speedup_vs_tml_cudagraph_x": round(tml_cg_ms / bi_cg_ms, 3),
                    "tml_vs_sdpa_cudagraph_pct": round(100.0 * sdpa_cg_ms / tml_cg_ms, 1),
                    "bi_cudagraph_hbm_gbs": round(kv_bytes / (bi_cg_ms * 1e-3) / 1e9, 1),
                    "sdpa_cudagraph_hbm_gbs": round(kv_bytes / (sdpa_cg_ms * 1e-3) / 1e9, 1),
                    "tml_cudagraph_hbm_gbs": round(kv_bytes / (tml_cg_ms * 1e-3) / 1e9, 1),
                    "bi_output_sha256": sha256_bf16(o_out),
                    "sdpa_output_sha256": sha256_bf16(s_out),
                    "tml_output_sha256": sha256_bf16(t_out),
                }
                attn_rows.append(row_a)
                print(
                    f"  [{tag} Attn B={B_attn} T={T_kv:5d} S={S_cur}] CG: "
                    f"SDPA={row_a['sdpa_cg_us']:6.1f}us | TML={row_a['tml_cg_us']:6.1f}us | "
                    f"BI={row_a['bi_cg_us']:6.1f}us ({row_a['bi_cudagraph_hbm_gbs']:6.1f} GB/s, "
                    f"{row_a['bi_speedup_vs_sdpa_cudagraph_x']:.2f}x SDPA, {row_a['bi_speedup_vs_tml_cudagraph_x']:.2f}x TML)",
                    flush=True,
                )

            del q6, q1, k, v, causal_mask_6, bm_6
            torch.cuda.empty_cache()
        attn_by_B[B_attn] = attn_rows

    # ==========================================================================
    # Part 4 (B200 only): Fresh post-/simplify B200 TP=1 Cross-Fleet Ref Hashes
    # ==========================================================================
    b200_crossfleet_ref = None
    if tag == "b200":
        print("[b200] Computing post-/simplify TP=1 cross-fleet 4-layer rollout SHA-256 reference...", flush=True)
        b200_crossfleet_ref = _compute_b200_crossfleet_ref(dev)
        print(f"[b200] Cross-fleet ref chosen={b200_crossfleet_ref['b200_ref_chosen_sha256'][:16]}", flush=True)

    payload = {
        "tag": tag,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_info": {
            "tag": tag,
            "device_name": props.name,
            "compute_capability": f"sm_{props.major}{props.minor}",
            "sm_count": props.multi_processor_count,
            "total_memory_gb": round(props.total_memory / (1024**3), 2),
            "l2_cache_mb": round(l2_bytes / (1024**2), 2),
            "flush_buffer_mb": round(flush_bytes / (1024**2), 2),
            "torch_version": str(torch.__version__),
            "triton_version": str(triton.__version__),
            "cuda_version": str(torch.version.cuda),
            "sustained_hbm_copy_gbs": sustained_gbs,
            "cublas_4096_bf16_tflops": cublas_4096_tflops,
        },
        "init_meta": init_meta,
        "selected_large_narrow": {str(k): list(v) for k, v in getattr(fio_gemm, "_LARGE_NARROW_BEST", {}).items()},
        "selected_2stg_tma": {str(k): list(v) for k, v in getattr(fio_gemm, "_TMA_2STG_BEST", {}).items()},
        "selected_tma": {str(k): list(v) for k, v in getattr(fio_gemm, "_TMA_BEST_CACHE", {}).items()},
        "atom_class": init_meta["silicon_probe"]["dominant_atom_class"],
        "tml_overrides_meta": tml_overrides_meta,
        "input_digests": input_digests,
        "suites_280": suites_280,
        "extra_red_parity": extra_red_parity,
        "benchmark_report": bench_report,
        "attention_b1": attn_by_B[1],
        "attention_b8": attn_by_B[8],
        "tml_flex_kernel_options": flex_kopts,
        "b200_crossfleet_ref": b200_crossfleet_ref,
    }
    return json.dumps(payload).encode("utf-8")


@app.function(gpu="H100", timeout=1800)
def run_phase_a_h100() -> bytes:
    return _run_phase_a_impl("h100")


@app.function(gpu="B200", timeout=1800)
def run_phase_a_b200() -> bytes:
    return _run_phase_a_impl("b200")


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    print("Phase A: Spawning 1x H100 + 1x B200 in parallel (2 GPUs total)...", flush=True)
    f_h100 = run_phase_a_h100.spawn()
    f_b200 = run_phase_a_b200.spawn()

    h100_data = json.loads(f_h100.get().decode("utf-8"))
    b200_data = json.loads(f_b200.get().decode("utf-8"))

    # Save fresh B200 cross-fleet reference into scratch for Phase B!
    # B200 cross-fleet reference is computed on-demand by modal_nvlink_tp_oneshot.py if not supplied

    # 1. Build cross_chip_h100_vs_b200_parity.json (280 cells across stock, tml, ours)
    assert h100_data["input_digests"] == b200_data["input_digests"], "Input digest mismatch!"
    cross_by_stack: dict[str, Any] = {}
    suites_detail: dict[str, Any] = {"mm": {}, "linear": {}, "reductions": {}}

    for stack in ("stock", "tml", "ours"):
        tot = 0
        matched = 0
        for cat in ("mm", "linear", "reductions"):
            for name in h100_data["suites_280"][cat]:
                hs = h100_data["suites_280"][cat][name][stack]["sha256_by_B"]
                bs = b200_data["suites_280"][cat][name][stack]["sha256_by_B"]
                m_bs = [int(k) for k in hs if hs[k] != bs[k]]
                ok = len(hs) - len(m_bs)
                tot += len(hs)
                matched += ok
                if stack == "ours":
                    suites_detail[cat][name] = {
                        "cells_compared": len(hs),
                        "cells_sha256_identical": ok,
                        "mismatching_Bs": m_bs,
                        "sample_sha256_B1": hs["1"],
                        "sample_sha256_B4096": hs["4096"],
                    }
        cross_by_stack[stack] = {
            "total_cells_compared": tot,
            "matching_cells": matched,
            "mismatching_cells": tot - matched,
            "exact_pct": round(100.0 * matched / max(1, tot), 2),
        }

    assert cross_by_stack["ours"]["matching_cells"] == 280, f"Ours cross-chip failed: {cross_by_stack['ours']}"

    # Also check extra reductions cross-chip match!
    extra_red_xchip = {}
    for rname in h100_data["extra_red_parity"]:
        hp = h100_data["extra_red_parity"][rname]
        bp = b200_data["extra_red_parity"][rname]
        extra_red_xchip[rname] = {
            "ours_B1_B4096_identical": (hp["ours_sha256_B1"] == bp["ours_sha256_B1"] and hp["ours_sha256_B4096"] == bp["ours_sha256_B4096"]),
            "tml_B1_B4096_identical": (hp["tml_sha256_B1"] == bp["tml_sha256_B1"] and hp["tml_sha256_B4096"] == bp["tml_sha256_B4096"]),
            "sample_sha256_B1": hp["ours_sha256_B1"],
            "sample_sha256_B4096": hp["ours_sha256_B4096"],
        }

    cross_report = {
        "timestamp_utc": h100_data["timestamp_utc"],
        "h100_atom_class": h100_data["atom_class"],
        "b200_atom_class": b200_data["atom_class"],
        "atom_class_identical": h100_data["atom_class"] == b200_data["atom_class"],
        "input_digests_identical": True,
        "total_cells_compared": 280,
        "matching_cells": cross_by_stack["ours"]["matching_cells"],
        "mismatching_cells": cross_by_stack["ours"]["mismatching_cells"],
        "cross_chip_summary_by_stack": cross_by_stack,
        "suites": suites_detail,
        "extra_reductions_cross_chip": extra_red_xchip,
    }
    (RESULTS_DIR / "cross_chip_h100_vs_b200_parity.json").write_text(
        json.dumps(cross_report, indent=2), encoding="utf-8"
    )

    # 2. Refresh h100_sm90_results.json and b200_sm100a_results.json (preserving all existing keys + sass_ptx_audit)
    for fname, d in (("h100_sm90_results.json", h100_data), ("b200_sm100a_results.json", b200_data)):
        fpath = RESULTS_DIR / fname
        prev = json.loads(fpath.read_text(encoding="utf-8")) if fpath.exists() else {}
        prev["timestamp_utc"] = d["timestamp_utc"]
        prev["device_info"] = d["device_info"]
        prev["fleet_invariant_init"] = d["init_meta"]
        prev["tml_overrides_meta"] = d["tml_overrides_meta"]
        prev["selected_large_narrow"] = d["selected_large_narrow"]
        prev["selected_2stg_tma"] = d["selected_2stg_tma"]
        prev["selected_tma"] = d["selected_tma"]
        prev["input_digests"] = d["input_digests"]
        par_rep: dict[str, Any] = {"mm": {}, "linear": {}, "reductions": {}}
        for cat in ("mm", "linear", "reductions"):
            for name, st_dict in d["suites_280"][cat].items():
                par_rep[cat][name] = {
                    "stock_bit_mismatches": st_dict["stock"]["total_bit_mismatches"],
                    "tml_bit_mismatches": st_dict["tml"]["total_bit_mismatches"],
                    "fleet_invariant": st_dict["ours"],
                }
        prev["parity_report"] = par_rep
        prev["benchmark_report"] = d["benchmark_report"]
        fpath.write_text(json.dumps(prev, indent=2), encoding="utf-8")

    # 3. Build attention_flashdecode_results.json (B=1 top-level h100/b200 + B=8 h100_b8/b200_b8 + TML FlexAttention!)
    def _annotate_cross(h_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> dict[str, Any]:
        bi_ok = sdpa_ok = tml_ok = 0
        for rh, rb in zip(h_rows, b_rows, strict=True):
            eq_bi = rh["bi_output_sha256"] == rb["bi_output_sha256"]
            eq_sdpa = rh["sdpa_output_sha256"] == rb["sdpa_output_sha256"]
            eq_tml = rh["tml_output_sha256"] == rb["tml_output_sha256"]
            rh["cross_chip_b200_sha256_identical_bi"] = eq_bi
            rh["cross_chip_b200_sha256_identical_sdpa"] = eq_sdpa
            rh["cross_chip_b200_sha256_identical_tml"] = eq_tml
            rb["cross_chip_h100_sha256_identical_bi"] = eq_bi
            rb["cross_chip_h100_sha256_identical_sdpa"] = eq_sdpa
            rb["cross_chip_h100_sha256_identical_tml"] = eq_tml
            bi_ok += int(eq_bi)
            sdpa_ok += int(eq_sdpa)
            tml_ok += int(eq_tml)
        n = len(h_rows)
        return {
            "bi_h100_eq_b200": f"{bi_ok}/{n}",
            "sdpa_h100_eq_b200": f"{sdpa_ok}/{n}",
            "tml_h100_eq_b200": f"{tml_ok}/{n}",
            "bi_all_match": bi_ok == n,
            "sdpa_all_match": sdpa_ok == n,
            "tml_all_match": tml_ok == n,
        }

    x_b1 = _annotate_cross(h100_data["attention_b1"], b200_data["attention_b1"])
    x_b8 = _annotate_cross(h100_data["attention_b8"], b200_data["attention_b8"])
    assert x_b1["bi_all_match"] and x_b8["bi_all_match"], f"BI-FlashDecode cross-chip mismatch: B1={x_b1} B8={x_b8}"

    attn_report = {
        "timestamp_utc": h100_data["timestamp_utc"],
        "config": {"H_q": 32, "H_kv": 8, "D_h": 128, "page_size": 64, "n_splits": 32},
        "tml_flex_kernel_options": h100_data["tml_flex_kernel_options"],
        "cross_chip_h100_vs_b200_bi_identical_cells": x_b1["bi_h100_eq_b200"],
        "cross_chip_h100_vs_b200_summary": {"B1": x_b1, "B8": x_b8},
        "h100": h100_data["attention_b1"],
        "b200": b200_data["attention_b1"],
        "h100_b8": h100_data["attention_b8"],
        "b200_b8": b200_data["attention_b8"],
    }
    (RESULTS_DIR / "attention_flashdecode_results.json").write_text(
        json.dumps(attn_report, indent=2), encoding="utf-8"
    )

    m26_ok = sum(
        1
        for mname in h100_data["benchmark_report"]["modern_2026_mm"]
        if (
            h100_data["benchmark_report"]["modern_2026_mm"][mname]["fio_sha256_B1"]
            == b200_data["benchmark_report"]["modern_2026_mm"][mname]["fio_sha256_B1"]
            and h100_data["benchmark_report"]["modern_2026_mm"][mname]["fio_sha256_B4096"]
            == b200_data["benchmark_report"]["modern_2026_mm"][mname]["fio_sha256_B4096"]
        )
    )

    print("\n================ PHASE A SUMMARY ================", flush=True)
    print("Cross-chip H100 vs B200 (280 cells):", json.dumps(cross_by_stack), flush=True)
    print(f"Modern 2026 GEMM H100==B200: {m26_ok}/4", flush=True)
    print("Extra reductions cross-chip:", {k: v["ours_B1_B4096_identical"] for k, v in extra_red_xchip.items()}, flush=True)
    print("Attention cross-chip B1:", x_b1, flush=True)
    print("Attention cross-chip B8:", x_b8, flush=True)
    print(f"Phase A finished in {time.perf_counter() - t0:.1f}s!", flush=True)
