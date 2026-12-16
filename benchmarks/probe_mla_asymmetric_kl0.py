#!/usr/bin/env python3
"""
Silicon Benchmark & Cross-Chip Verification for Zero-Overhead `KL = 0` MLA (`mla.py`).

Runs on real Modal NVIDIA H100 (`sm_90`) and NVIDIA B200 (`sm_100a`) under strict
cold-L2 timing (>= 3x B200 L2 = 400 MiB float32 flush buffer):

  (a) DeepSeek-V3 MLA Layer (`H=128, d_nope=128, d_rope=64, d_c=512, d_v=128`):
      - Causal prefill / trainer across `S in {1024, 4096, 16384}` comparing:
          1. Symmetric Uncompressed (`F_2`, stock cuDNN/Flash SDPA; `KL > 0` vs absorbed decode)
          2. Symmetric Absorbed (`F_1`, absorbed fwd + tiled Triton absorbed bwd; `KL = 0`, slow)
          3. Ours (`AsymmetricMLAFn` + `S_split=2048` FP32 binary-tree + cached `(O_abs, LSE_abs)`
             uncompressed SDPA backward with ZERO second attention forward pass)
      - Decode (`B in {1, 4, 8, 16}`, `S_q = 1`, `S_kv in {16384, 32768}`):
          1. Ours (`S_split=2048` L2-resident FP32 Split-KV for `B <= 8` / in-kernel fold for `B >= 16`)
          2. Unsplit Absorbed (`S_split=32768`, `num_splits=1`)
          3. Uncompressed Decode (`F_2` decompress + SDPA roofline wall)
      - Bitwise cross-chip (`H100 == B200`) and cross-regime (`1`-tok dynamic/static decode == `16K`
        prefill, `B=1 == B=16`, Path A Split-KV == Path B persistent in-kernel fold) SHA-256 parity
      - GPU FP64 gradient cosine fidelity (`>= 0.9999`), async PCIe offload (`offload_o_lse=True`),
        and CUDA 256-expert Top-8 MoE `CheckpointError` reproduction vs. `MoETopKReplayTape` fix.

  (b) End-to-End Cross-Chip `H100 Decode Sampler -> B200 Asymmetric Trainer` 30-Step GRPO Loop:
      - 4-layer MLA (`H=16, d_nope=64, d_rope=32, d_c=128, d_v=64, D=512`) + Top-8-of-64 MoE
        transformer with `torch.utils.checkpoint(..., use_reentrant=False)` on B200 trainer.
      - Compares `ours_asymmetric_mla` vs. `stock_uncompressed_mla` across 30 GRPO updates
        (`B_roll=16, L_prompt=64, N_gen=64` = `30,720` generated tokens/arm): chosen-token FP32 bit
        flips, `KL(sampler || trainer)`, reward progression, and step latency.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_mla_asymmetric_kl0.json"

# Reuse the exact cached image spec from `benchmarks/probe_tbik_comparison.py`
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

app = modal.App("fio-probe-mla-asymmetric-kl0", image=image)


def _sha256_tensor(t: Any) -> str:
    import torch

    arr = t.detach().cpu().contiguous()
    if arr.dtype == torch.bfloat16:
        b = arr.view(torch.uint16).numpy().tobytes()
    elif arr.dtype == torch.float32:
        b = arr.view(torch.uint32).numpy().tobytes()
    else:
        b = arr.numpy().tobytes()
    return hashlib.sha256(b).hexdigest()


# ==============================================================================
# Part (a): DeepSeek-V3 MLA Layer Microbenchmark, Parity & Gradient Fidelity
# ==============================================================================


def _build_triton_sym_absorbed_bwd():
    """Fast tiled Triton absorbed MLA backward (O(S) memory) for fair `Symmetric Absorbed` baseline timing."""
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _sym_abs_dq_kernel(
        Q_abs_ptr, Q_rope_ptr, C_kv_ptr, K_rope_ptr, O_lat_ptr, dO_lat_ptr, LSE_ptr,
        dQ_abs_ptr, dQ_rope_ptr,
        stride_qs, stride_qh, stride_qd,
        stride_qrs, stride_qrh, stride_qrd,
        stride_cs, stride_cd,
        stride_ks, stride_kd,
        stride_lh, stride_ls,
        sm_scale,
        S_LEN,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        h_idx = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < S_LEN
        m64 = m_offs.to(tl.int64)
        n_offs = tl.arange(0, BLOCK_N)
        d0 = tl.arange(0, 128).to(tl.int64)
        d1 = d0 + 128
        d2 = d0 + 256
        d3 = d0 + 384
        dr = tl.arange(0, 64).to(tl.int64)

        s_qs = stride_qs + z64
        s_qh = stride_qh + z64
        s_qd = stride_qd + z64
        s_qrs = stride_qrs + z64
        s_qrh = stride_qrh + z64
        s_qrd = stride_qrd + z64
        s_cs = stride_cs + z64
        s_cd = stride_cd + z64
        s_ks = stride_ks + z64
        s_kd = stride_kd + z64

        qh_off = h_idx * s_qh
        qrh_off = h_idx * s_qrh

        q0 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        q1 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        q2 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        q3 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        qr = tl.load(Q_rope_ptr + m64[:, None] * s_qrs + qrh_off + dr[None, :] * s_qrd, mask=m_mask[:, None], other=0.0)

        do0 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        do1 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        do2 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        do3 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, mask=m_mask[:, None], other=0.0)

        o0 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        o1 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        o2 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
        o3 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, mask=m_mask[:, None], other=0.0)

        delta = (
            tl.sum(do0.to(tl.float32) * o0.to(tl.float32), axis=1)
            + tl.sum(do1.to(tl.float32) * o1.to(tl.float32), axis=1)
            + tl.sum(do2.to(tl.float32) * o2.to(tl.float32), axis=1)
            + tl.sum(do3.to(tl.float32) * o3.to(tl.float32), axis=1)
        )
        lse = tl.load(LSE_ptr + h_idx * (stride_lh + z64) + m64 * (stride_ls + z64), mask=m_mask, other=0.0)

        dq0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dq3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        dqr = tl.zeros([BLOCK_M, 64], dtype=tl.float32)

        max_n = tl.minimum((pid_m + 1) * BLOCK_M, S_LEN)
        for n0 in range(0, max_n, BLOCK_N):
            k_offs = n0 + n_offs
            k_mask = k_offs < S_LEN
            k64 = k_offs.to(tl.int64)
            c0 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d0[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
            c1 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d1[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
            c2 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d2[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
            c3 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d3[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
            kr = tl.load(K_rope_ptr + k64[:, None] * s_ks + dr[None, :] * s_kd, mask=k_mask[:, None], other=0.0)

            s_tile = (
                tl.dot(q0, tl.trans(c0))
                + tl.dot(q1, tl.trans(c1))
                + tl.dot(q2, tl.trans(c2))
                + tl.dot(q3, tl.trans(c3))
                + tl.dot(qr, tl.trans(kr))
            ) * sm_scale
            causal = (k_offs[None, :] <= m_offs[:, None]) & k_mask[None, :] & m_mask[:, None]
            p = tl.where(causal, tl.exp(s_tile - lse[:, None]), 0.0)

            dp = (
                tl.dot(do0, tl.trans(c0))
                + tl.dot(do1, tl.trans(c1))
                + tl.dot(do2, tl.trans(c2))
                + tl.dot(do3, tl.trans(c3))
            )
            ds = (p * (dp - delta[:, None]) * sm_scale).to(q0.dtype)
            dq0 += tl.dot(ds, c0)
            dq1 += tl.dot(ds, c1)
            dq2 += tl.dot(ds, c2)
            dq3 += tl.dot(ds, c3)
            dqr += tl.dot(ds, kr)

        tl.store(dQ_abs_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, dq0.to(q0.dtype), mask=m_mask[:, None])
        tl.store(dQ_abs_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, dq1.to(q0.dtype), mask=m_mask[:, None])
        tl.store(dQ_abs_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, dq2.to(q0.dtype), mask=m_mask[:, None])
        tl.store(dQ_abs_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, dq3.to(q0.dtype), mask=m_mask[:, None])
        tl.store(dQ_rope_ptr + m64[:, None] * s_qrs + qrh_off + dr[None, :] * s_qrd, dqr.to(qr.dtype), mask=m_mask[:, None])

    @triton.jit
    def _sym_abs_dkv_kernel(
        Q_abs_ptr, Q_rope_ptr, C_kv_ptr, K_rope_ptr, O_lat_ptr, dO_lat_ptr, LSE_ptr,
        dC_part_ptr, dKr_part_ptr,
        stride_qs, stride_qh, stride_qd,
        stride_qrs, stride_qrh, stride_qrd,
        stride_cs, stride_cd,
        stride_ks, stride_kd,
        stride_lh, stride_ls,
        sm_scale,
        S_LEN,
        H_PER_GRP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        grp_idx = tl.program_id(1)
        z64 = tl.zeros((), dtype=tl.int64)

        k_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = k_offs < S_LEN
        k64 = k_offs.to(tl.int64)
        m_local = tl.arange(0, BLOCK_M)
        d0 = tl.arange(0, 128).to(tl.int64)
        d1 = d0 + 128
        d2 = d0 + 256
        d3 = d0 + 384
        dr = tl.arange(0, 64).to(tl.int64)

        s_qs = stride_qs + z64
        s_qh = stride_qh + z64
        s_qd = stride_qd + z64
        s_qrs = stride_qrs + z64
        s_qrh = stride_qrh + z64
        s_qrd = stride_qrd + z64
        s_cs = stride_cs + z64
        s_cd = stride_cd + z64
        s_ks = stride_ks + z64
        s_kd = stride_kd + z64

        c0 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d0[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
        c1 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d1[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
        c2 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d2[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
        c3 = tl.load(C_kv_ptr + k64[:, None] * s_cs + d3[None, :] * s_cd, mask=k_mask[:, None], other=0.0)
        kr = tl.load(K_rope_ptr + k64[:, None] * s_ks + dr[None, :] * s_kd, mask=k_mask[:, None], other=0.0)

        dc0 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dc1 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dc2 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dc3 = tl.zeros([BLOCK_N, 128], dtype=tl.float32)
        dkr = tl.zeros([BLOCK_N, 64], dtype=tl.float32)

        h_start = grp_idx * H_PER_GRP
        for dh in range(H_PER_GRP):
            h_i64 = (h_start + dh) + z64
            qh_off = h_i64 * s_qh
            qrh_off = h_i64 * s_qrh
            for m0 in range(pid_n * BLOCK_N, S_LEN, BLOCK_M):
                m_offs = m0 + m_local
                m_mask = m_offs < S_LEN
                m64 = m_offs.to(tl.int64)

                q0 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                q1 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                q2 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                q3 = tl.load(Q_abs_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                qr = tl.load(Q_rope_ptr + m64[:, None] * s_qrs + qrh_off + dr[None, :] * s_qrd, mask=m_mask[:, None], other=0.0)

                do0 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                do1 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                do2 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                do3 = tl.load(dO_lat_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, mask=m_mask[:, None], other=0.0)

                o0 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d0[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                o1 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d1[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                o2 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d2[None, :] * s_qd, mask=m_mask[:, None], other=0.0)
                o3 = tl.load(O_lat_ptr + m64[:, None] * s_qs + qh_off + d3[None, :] * s_qd, mask=m_mask[:, None], other=0.0)

                delta = (
                    tl.sum(do0.to(tl.float32) * o0.to(tl.float32), axis=1)
                    + tl.sum(do1.to(tl.float32) * o1.to(tl.float32), axis=1)
                    + tl.sum(do2.to(tl.float32) * o2.to(tl.float32), axis=1)
                    + tl.sum(do3.to(tl.float32) * o3.to(tl.float32), axis=1)
                )
                lse = tl.load(LSE_ptr + h_i64 * (stride_lh + z64) + m64 * (stride_ls + z64), mask=m_mask, other=0.0)

                s_tile = (
                    tl.dot(q0, tl.trans(c0))
                    + tl.dot(q1, tl.trans(c1))
                    + tl.dot(q2, tl.trans(c2))
                    + tl.dot(q3, tl.trans(c3))
                    + tl.dot(qr, tl.trans(kr))
                ) * sm_scale
                causal = (k_offs[None, :] <= m_offs[:, None]) & k_mask[None, :] & m_mask[:, None]
                p = tl.where(causal, tl.exp(s_tile - lse[:, None]), 0.0)
                dp = (
                    tl.dot(do0, tl.trans(c0))
                    + tl.dot(do1, tl.trans(c1))
                    + tl.dot(do2, tl.trans(c2))
                    + tl.dot(do3, tl.trans(c3))
                )
                ds = (p * (dp - delta[:, None]) * sm_scale).to(q0.dtype)
                pt = tl.trans(p.to(q0.dtype))
                dst = tl.trans(ds)

                dc0 += tl.dot(dst, q0) + tl.dot(pt, do0)
                dc1 += tl.dot(dst, q1) + tl.dot(pt, do1)
                dc2 += tl.dot(dst, q2) + tl.dot(pt, do2)
                dc3 += tl.dot(dst, q3) + tl.dot(pt, do3)
                dkr += tl.dot(dst, qr)

        g64 = grp_idx.to(tl.int64)
        s_len64 = S_LEN + z64
        dc_base = dC_part_ptr + g64 * s_len64 * 512 + k64[:, None] * 512
        dk_base = dKr_part_ptr + g64 * s_len64 * 64 + k64[:, None] * 64
        tl.store(dc_base + d0[None, :], dc0, mask=k_mask[:, None])
        tl.store(dc_base + d1[None, :], dc1, mask=k_mask[:, None])
        tl.store(dc_base + d2[None, :], dc2, mask=k_mask[:, None])
        tl.store(dc_base + d3[None, :], dc3, mask=k_mask[:, None])
        tl.store(dk_base + dr[None, :], dkr, mask=k_mask[:, None])

    def run_sym_abs_bwd(q_nope, q_abs, q_rope, c_kv, k_rope, w_uk, w_uv, o_lat, lse, grad_out, sm_scale):
        S, H, d_c = q_abs.shape[1], q_abs.shape[2], q_abs.shape[3]
        d_v = w_uv.shape[1]
        d_nope = w_uk.shape[1]
        # 1. Backprop through O_abs = O_lat @ W_UV^T
        do_h = grad_out.reshape(S, H, d_v).transpose(0, 1)
        ol_h = o_lat.reshape(S, H, d_c).transpose(0, 1)
        do_lat = torch.bmm(do_h, w_uv).transpose(0, 1).contiguous()  # [S, H, 512]
        dw_uv = torch.bmm(do_h.transpose(1, 2), ol_h)  # [H, d_v, 512]

        qa_3d = q_abs[0].contiguous()
        qr_3d = q_rope[0].contiguous()
        ck_2d = c_kv[0].contiguous()
        kr_2d = k_rope[0].contiguous()
        ol_3d = o_lat[0].contiguous()
        lse_2d = lse[0].contiguous()

        dq_abs = torch.empty_like(qa_3d)
        dq_rope = torch.empty_like(qr_3d)
        _sym_abs_dq_kernel[(triton.cdiv(S, 32), H)](
            qa_3d, qr_3d, ck_2d, kr_2d, ol_3d, do_lat, lse_2d,
            dq_abs, dq_rope,
            qa_3d.stride(0), qa_3d.stride(1), qa_3d.stride(2),
            qr_3d.stride(0), qr_3d.stride(1), qr_3d.stride(2),
            ck_2d.stride(0), ck_2d.stride(1),
            kr_2d.stride(0), kr_2d.stride(1),
            lse_2d.stride(0), lse_2d.stride(1),
            sm_scale, S,
            BLOCK_M=32, BLOCK_N=64, num_warps=4, num_stages=1,
        )

        n_grps = 8
        h_per_grp = H // n_grps
        dc_part = torch.empty((n_grps, S, d_c), dtype=torch.float32, device=q_abs.device)
        dkr_part = torch.empty((n_grps, S, 64), dtype=torch.float32, device=q_abs.device)
        _sym_abs_dkv_kernel[(triton.cdiv(S, 32), n_grps)](
            qa_3d, qr_3d, ck_2d, kr_2d, ol_3d, do_lat, lse_2d,
            dc_part, dkr_part,
            qa_3d.stride(0), qa_3d.stride(1), qa_3d.stride(2),
            qr_3d.stride(0), qr_3d.stride(1), qr_3d.stride(2),
            ck_2d.stride(0), ck_2d.stride(1),
            kr_2d.stride(0), kr_2d.stride(1),
            lse_2d.stride(0), lse_2d.stride(1),
            sm_scale, S,
            H_PER_GRP=h_per_grp, BLOCK_M=32, BLOCK_N=32, num_warps=4, num_stages=1,
        )
        dc_kv = dc_part.sum(dim=0).to(c_kv.dtype).unsqueeze(0)
        dk_rope = dkr_part.sum(dim=0).to(k_rope.dtype).unsqueeze(0)

        # 3. Backprop through q_abs = q_nope @ W_UK
        dqa_h = dq_abs.transpose(0, 1)
        qn_h = q_nope.reshape(S, H, d_nope).transpose(0, 1)
        dq_nope = torch.bmm(dqa_h, w_uk.transpose(1, 2)).transpose(0, 1).unsqueeze(0)
        dw_uk = torch.bmm(qn_h.transpose(1, 2), dqa_h)
        return dq_nope, dq_rope.unsqueeze(0), dc_kv, dk_rope, dw_uk, dw_uv

    return run_sym_abs_bwd


def _run_part_a_on_gpu() -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import CheckpointError, checkpoint

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops.mla import (
        MLAPrimalCacheTape,
        MoETopKReplayTape,
        _mla_latent_attention_forward,
        asymmetric_linear,
        asymmetric_mla_attention,
        load_flash_mla_extension,
        mla_absorbed_forward,
    )
    from fleet_invariant_ops.ops import batch_invariant_bmm
    from fleet_invariant_ops.reductions import batch_invariant_rmsnorm

    dev = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{cc_maj}{cc_min}"
    fio.init_fleet_invariant_ops(dev)
    flash_mla_cuda_meta = load_flash_mla_extension(dev)
    assert flash_mla_cuda_meta.get("available", False), f"C++ FlashMLA extension failed: {flash_mla_cuda_meta}"

    # Strict >= 3x B200 L2 (126 MiB * 3 = 378 MiB -> 400 MiB flush buffer)
    l2_flush = torch.empty((100 * 1024 * 1024,), dtype=torch.float32, device=dev)

    def bench_cold_ms(fn, n_warm: int = 5, n_rep: int = 15) -> float:
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize(dev)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        for i in range(n_rep):
            l2_flush.zero_()
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize(dev)
        times = [starts[i].elapsed_time(ends[i]) for i in range(n_rep)]
        return float(statistics.median(times))

    # DeepSeek-V3 MLA dimensions
    H, d_nope, d_rope, d_c, d_v = 128, 128, 64, 512, 128
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    s_split = 2048

    # Probe which CUDA SDPA backward backend activates on this GPU for d_qk=192, d_v=128
    sdpa_bwd_backend = "fallback"
    with torch.no_grad():
        q_p = torch.randn(1, H, 128, d_nope + d_rope, dtype=torch.bfloat16, device=dev)
        k_p = torch.randn(1, H, 128, d_nope + d_rope, dtype=torch.bfloat16, device=dev)
        v_p = torch.randn(1, H, 128, d_v, dtype=torch.bfloat16, device=dev)
        o_p = torch.randn(1, H, 128, d_v, dtype=torch.bfloat16, device=dev)
        do_p = torch.randn(1, H, 128, d_v, dtype=torch.bfloat16, device=dev)
        lse_p = torch.zeros(1, H, 128, dtype=torch.float32, device=dev)
        ps = torch.zeros((), dtype=torch.int64, device=dev)
        po = torch.zeros((), dtype=torch.int64, device=dev)
        try:
            torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                do_p, q_p, k_p, v_p, o_p, lse_p.unsqueeze(-1), ps, po, None, None, None, 128, 128, 0.0, True, scale=sm_scale
            )
            sdpa_bwd_backend = "cudnn_sdpa_bwd"
        except Exception:
            try:
                pad = d_nope + d_rope - d_v
                torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    F.pad(do_p, (0, pad)), q_p, k_p, F.pad(v_p, (0, pad)), F.pad(o_p, (0, pad)),
                    lse_p, None, None, 128, 128, 0.0, True, ps, po, scale=sm_scale
                )
                sdpa_bwd_backend = "flash_attn_bwd_padded"
            except Exception:
                sdpa_bwd_backend = "efficient_attn_bwd"
        del q_p, k_p, v_p, o_p, do_p, lse_p

    run_sym_abs_bwd = _build_triton_sym_absorbed_bwd()

    # Deterministic inputs for S_max = 16384 (identical on H100 & B200 via CPU generator)
    g_cpu = torch.Generator(device="cpu").manual_seed(20261216)
    S_max = 16384
    qn_all = (torch.randn(1, S_max, H, d_nope, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)
    qr_all = (torch.randn(1, S_max, H, d_rope, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)
    ck_all = (torch.randn(1, S_max, d_c, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)
    kr_all = (torch.randn(1, S_max, d_rope, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)
    wuk = (torch.randn(H, d_nope, d_c, generator=g_cpu) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16).to(dev)
    wuv = (torch.randn(H, d_v, d_c, generator=g_cpu) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16).to(dev)
    do_all = (torch.randn(1, S_max, H, d_v, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)

    prefill_results: dict[str, Any] = {}
    parity_hashes: dict[str, str] = {}

    for S in (1024, 4096, 16384):
        qn = qn_all[:, :S].contiguous()
        qr = qr_all[:, :S].contiguous()
        ck = ck_all[:, :S].contiguous()
        kr = kr_all[:, :S].contiguous()
        grad_o = do_all[:, :S].contiguous()
        n_rep = 15 if S <= 4096 else 9

        # 1. Symmetric Uncompressed (F_2): stock cuDNN/Flash SDPA forward + backward
        def uncomp_fwd(qn_=qn, qr_=qr, ck_=ck, kr_=kr, s_=S):
            c2 = ck_.reshape(s_, d_c)
            kn = torch.matmul(c2, wuk.reshape(H * d_nope, d_c).t()).view(1, s_, H, d_nope)
            v = torch.matmul(c2, wuv.reshape(H * d_v, d_c).t()).view(1, s_, H, d_v)
            q_f = torch.cat([qn_, qr_], dim=-1).transpose(1, 2)
            k_f = torch.cat([kn, kr_.unsqueeze(2).expand(1, s_, H, d_rope)], dim=-1).transpose(1, 2)
            return F.scaled_dot_product_attention(q_f, k_f, v.transpose(1, 2), is_causal=True, scale=sm_scale).transpose(1, 2)

        def uncomp_fwd_nograd(fn=uncomp_fwd):
            with torch.no_grad():
                return fn()

        def uncomp_fwd_bwd(qn_=qn, qr_=qr, ck_=ck, kr_=kr, go_=grad_o, s_=S):
            qn_g = qn_.detach().requires_grad_(True)
            qr_g = qr_.detach().requires_grad_(True)
            ck_g = ck_.detach().requires_grad_(True)
            kr_g = kr_.detach().requires_grad_(True)
            wuk_g = wuk.detach().requires_grad_(True)
            wuv_g = wuv.detach().requires_grad_(True)
            c2 = ck_g.reshape(s_, d_c)
            kn = torch.matmul(c2, wuk_g.reshape(H * d_nope, d_c).t()).view(1, s_, H, d_nope)
            v = torch.matmul(c2, wuv_g.reshape(H * d_v, d_c).t()).view(1, s_, H, d_v)
            q_f = torch.cat([qn_g, qr_g], dim=-1).transpose(1, 2)
            k_f = torch.cat([kn, kr_g.unsqueeze(2).expand(1, s_, H, d_rope)], dim=-1).transpose(1, 2)
            out = F.scaled_dot_product_attention(q_f, k_f, v.transpose(1, 2), is_causal=True, scale=sm_scale).transpose(1, 2)
            out.backward(go_)

        with torch.no_grad():
            o_uncomp = uncomp_fwd().contiguous()
        uncomp_fwd_ms = bench_cold_ms(uncomp_fwd_nograd, n_warm=4, n_rep=n_rep)
        uncomp_fb_ms = bench_cold_ms(uncomp_fwd_bwd, n_warm=3, n_rep=n_rep)
        uncomp_bwd_ms = max(uncomp_fb_ms - uncomp_fwd_ms, 0.0)

        # 2. Ours: C++ wgmma/tcgen05 absorbed primal forward (`backend="auto"`) + AsymmetricMLAFn cached-(O_abs, LSE_abs) bwd
        o_abs, lse_abs = mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, s_split=s_split, is_causal=True)
        o_triton, lse_triton = mla_absorbed_forward(
            qn, qr, ck, kr, wuk, wuv, s_split=s_split, is_causal=True, backend="triton"
        )
        cpp_vs_triton_o_flips = int((o_abs.view(torch.uint16) != o_triton.view(torch.uint16)).sum().item())
        cpp_vs_triton_lse_flips = int((lse_abs.view(torch.uint32) != lse_triton.view(torch.uint32)).sum().item())
        assert cpp_vs_triton_o_flips == 0 and cpp_vs_triton_lse_flips == 0, (
            f"C++ vs Triton mismatch at S={S}: o_flips={cpp_vs_triton_o_flips}, lse_flips={cpp_vs_triton_lse_flips}"
        )
        parity_hashes[f"prefill_S{S}_o"] = _sha256_tensor(o_abs)
        parity_hashes[f"prefill_S{S}_lse"] = _sha256_tensor(lse_abs)

        uncomp_flips = int((o_uncomp.view(torch.uint16) != o_abs.view(torch.uint16)).sum().item())
        uncomp_flip_pct = 100.0 * uncomp_flips / o_abs.numel()

        def ours_fwd_only(qn_=qn, qr_=qr, ck_=ck, kr_=kr):
            return mla_absorbed_forward(qn_, qr_, ck_, kr_, wuk, wuv, s_split=s_split, is_causal=True)

        def triton_fwd_only(qn_=qn, qr_=qr, ck_=ck, kr_=kr):
            return mla_absorbed_forward(qn_, qr_, ck_, kr_, wuk, wuv, s_split=s_split, is_causal=True, backend="triton")

        ours_fwd_ms = bench_cold_ms(ours_fwd_only, n_warm=4, n_rep=n_rep)
        triton_fwd_ms = bench_cold_ms(triton_fwd_only, n_warm=3, n_rep=max(5, n_rep - 4))

        # Also isolate core absorbed latent attention ms/TFLOP/s (excluding q_abs / o_abs BMMs)
        with torch.no_grad():
            qn_h = qn.reshape(S, H, d_nope).transpose(0, 1)
            q_abs_pre = batch_invariant_bmm(qn_h, wuk).transpose(0, 1).contiguous().view(1, S, H, d_c)
            q_pos_s = torch.arange(S, device=dev, dtype=torch.int32)
            o_lat_pre, lse_pre = _mla_latent_attention_forward(q_abs_pre, qr, ck, kr, q_pos_s, sm_scale, s_split=s_split)

        def latent_cpp_only(qa_=q_abs_pre, qr_=qr, ck_=ck, kr_=kr, qp_=q_pos_s):
            return _mla_latent_attention_forward(qa_, qr_, ck_, kr_, qp_, sm_scale, s_split=s_split, backend="cuda")

        def latent_triton_only(qa_=q_abs_pre, qr_=qr, ck_=ck, kr_=kr, qp_=q_pos_s):
            return _mla_latent_attention_forward(qa_, qr_, ck_, kr_, qp_, sm_scale, s_split=s_split, backend="triton")

        ours_latent_fwd_ms = bench_cold_ms(latent_cpp_only, n_warm=4, n_rep=n_rep)
        triton_latent_fwd_ms = bench_cold_ms(latent_triton_only, n_warm=3, n_rep=max(5, n_rep - 4))

        # Causal absorbed latent core attention FLOPs: 2 * H * (S*(S+1)/2) * (d_c + d_rope + d_c)
        latent_flops = float(H) * float(S) * float(S + 1) * float(2 * d_c + d_rope)
        ours_latent_tflops = (latent_flops / (ours_latent_fwd_ms * 1e-3)) / 1e12
        triton_latent_tflops = (latent_flops / (triton_latent_fwd_ms * 1e-3)) / 1e12

        def ours_fwd_bwd(qn_=qn, qr_=qr, ck_=ck, kr_=kr, go_=grad_o):
            qn_g = qn_.detach().requires_grad_(True)
            qr_g = qr_.detach().requires_grad_(True)
            ck_g = ck_.detach().requires_grad_(True)
            kr_g = kr_.detach().requires_grad_(True)
            wuk_g = wuk.detach().requires_grad_(True)
            wuv_g = wuv.detach().requires_grad_(True)
            out = asymmetric_mla_attention(qn_g, qr_g, ck_g, kr_g, wuk_g, wuv_g, sm_scale=sm_scale, s_split=s_split, is_causal=True)
            out.backward(go_)

        ours_fb_ms = bench_cold_ms(ours_fwd_bwd, n_warm=3, n_rep=n_rep)
        ours_bwd_ms = max(ours_fb_ms - ours_fwd_ms, 0.0)

        # Optional async PCIe host-pinned offload overhead check at S=4096, 16384
        offload_fb_ms = None
        if S >= 4096:
            def ours_offload_fb(qn_=qn, qr_=qr, ck_=ck, kr_=kr, go_=grad_o):
                qn_g = qn_.detach().requires_grad_(True)
                qr_g = qr_.detach().requires_grad_(True)
                ck_g = ck_.detach().requires_grad_(True)
                kr_g = kr_.detach().requires_grad_(True)
                wuk_g = wuk.detach().requires_grad_(True)
                wuv_g = wuv.detach().requires_grad_(True)
                out = asymmetric_mla_attention(
                    qn_g, qr_g, ck_g, kr_g, wuk_g, wuv_g,
                    sm_scale=sm_scale, s_split=s_split, is_causal=True, offload_o_lse=True,
                )
                out.backward(go_)
            offload_fb_ms = bench_cold_ms(ours_offload_fb, n_warm=2, n_rep=max(5, n_rep - 4))

        # 3. Symmetric Absorbed (F_1): absorbed forward + real tiled Triton absorbed backward
        def sym_bwd_call(qn_=qn, qa_=q_abs_pre, qr_=qr, ck_=ck, kr_=kr, ol_=o_lat_pre, lp_=lse_pre, go_=grad_o):
            return run_sym_abs_bwd(qn_, qa_, qr_, ck_, kr_, wuk, wuv, ol_, lp_, go_, sm_scale)

        sym_abs_bwd_ms = bench_cold_ms(sym_bwd_call, n_warm=2, n_rep=max(5, n_rep - 4))
        sym_abs_3f_ms = ours_fwd_ms + sym_abs_bwd_ms
        sym_abs_4f_ms = 2.0 * ours_fwd_ms + sym_abs_bwd_ms

        # Effective 4F (activation ckpt) and 5F (veRL old_log_prob) MLA layer times:
        uncomp_4f_ms = 2.0 * uncomp_fwd_ms + uncomp_bwd_ms
        uncomp_5f_ms = 3.0 * uncomp_fwd_ms + uncomp_bwd_ms
        ours_cached_4f_ms = ours_fb_ms

        prefill_results[f"S_{S}"] = {
            "S": S,
            "uncomp_fwd_ms": round(uncomp_fwd_ms, 4),
            "uncomp_bwd_ms": round(uncomp_bwd_ms, 4),
            "uncomp_3f_ms": round(uncomp_fb_ms, 4),
            "uncomp_4f_ms": round(uncomp_4f_ms, 4),
            "uncomp_5f_verl_ms": round(uncomp_5f_ms, 4),
            "uncomp_bf16_flip_pct_vs_absorbed": round(uncomp_flip_pct, 3),
            "sym_absorbed_fwd_ms": round(ours_fwd_ms, 4),
            "sym_absorbed_bwd_ms": round(sym_abs_bwd_ms, 4),
            "sym_absorbed_3f_ms": round(sym_abs_3f_ms, 4),
            "sym_absorbed_4f_ms": round(sym_abs_4f_ms, 4),
            "triton_fwd_ms": round(triton_fwd_ms, 4),
            "triton_latent_fwd_ms": round(triton_latent_fwd_ms, 4),
            "triton_latent_tflops": round(triton_latent_tflops, 2),
            "ours_latent_fwd_ms": round(ours_latent_fwd_ms, 4),
            "ours_latent_tflops": round(ours_latent_tflops, 2),
            "cpp_vs_triton_latent_speedup": round(triton_latent_fwd_ms / ours_latent_fwd_ms, 3),
            "cpp_vs_triton_fwd_speedup": round(triton_fwd_ms / ours_fwd_ms, 3),
            "cpp_vs_triton_o_flips": cpp_vs_triton_o_flips,
            "cpp_vs_triton_lse_flips": cpp_vs_triton_lse_flips,
            "ours_fwd_ms": round(ours_fwd_ms, 4),
            "ours_bwd_ms": round(ours_bwd_ms, 4),
            "ours_cached_4f_ms": round(ours_cached_4f_ms, 4),
            "ours_offload_4f_ms": round(offload_fb_ms, 4) if offload_fb_ms is not None else None,
            "speedup_vs_sym_absorbed_4f": round(sym_abs_4f_ms / ours_cached_4f_ms, 3),
            "ratio_vs_uncomp_4f": round(ours_cached_4f_ms / uncomp_4f_ms, 3),
            "ratio_vs_uncomp_5f_verl": round(ours_cached_4f_ms / uncomp_5f_ms, 3),
        }

    # --- Bitwise Invariance Checks on S=16384: 1-tok decode (dynamic & static) == 16K prefill, Path A == Path B ---
    o_16k, lse_16k = mla_absorbed_forward(qn_all, qr_all, ck_all, kr_all, wuk, wuv, s_split=s_split, is_causal=True)
    probe_positions = (0, 63, 2047, 2048, 4095, 16383)
    decode_prefill_parity: dict[str, Any] = {}
    for t in probe_positions:
        q_pos_t = torch.tensor([t], dtype=torch.int32, device=dev)
        o_dyn, lse_dyn = mla_absorbed_forward(
            qn_all[:, t : t + 1], qr_all[:, t : t + 1], ck_all[:, : t + 1], kr_all[:, : t + 1],
            wuk, wuv, q_pos=q_pos_t, s_split=s_split, is_causal=True,
        )
        o_stat, lse_stat = mla_absorbed_forward(
            qn_all[:, t : t + 1], qr_all[:, t : t + 1], ck_all, kr_all,
            wuk, wuv, q_pos=q_pos_t, s_split=s_split, is_causal=True,
        )
        # Explicit Path A (Split-KV) vs Path B (Persistent In-Kernel Fold) at t=16383
        o_path_a, lse_path_a = mla_absorbed_forward(
            qn_all[:, t : t + 1], qr_all[:, t : t + 1], ck_all, kr_all,
            wuk, wuv, q_pos=q_pos_t, s_split=s_split, is_causal=True, force_path="splitkv",
        )
        o_path_b, lse_path_b = mla_absorbed_forward(
            qn_all[:, t : t + 1], qr_all[:, t : t + 1], ck_all, kr_all,
            wuk, wuv, q_pos=q_pos_t, s_split=s_split, is_causal=True, force_path="inkernel",
        )
        o_tri_t, lse_tri_t = mla_absorbed_forward(
            qn_all[:, t : t + 1], qr_all[:, t : t + 1], ck_all, kr_all,
            wuk, wuv, q_pos=q_pos_t, s_split=s_split, is_causal=True, backend="triton",
        )
        flips_dyn = int((o_dyn.view(torch.uint16) != o_16k[:, t : t + 1].view(torch.uint16)).sum().item())
        flips_stat = int((o_stat.view(torch.uint16) != o_16k[:, t : t + 1].view(torch.uint16)).sum().item())
        flips_ab = int((o_path_a.view(torch.uint16) != o_path_b.view(torch.uint16)).sum().item())
        flips_cpp_tri = int((o_stat.view(torch.uint16) != o_tri_t.view(torch.uint16)).sum().item())
        lse_flips = (
            int((lse_dyn.view(torch.uint32) != lse_16k[:, :, t : t + 1].view(torch.uint32)).sum().item())
            + int((lse_stat.view(torch.uint32) != lse_16k[:, :, t : t + 1].view(torch.uint32)).sum().item())
            + int((lse_path_a.view(torch.uint32) != lse_path_b.view(torch.uint32)).sum().item())
            + int((lse_stat.view(torch.uint32) != lse_tri_t.view(torch.uint32)).sum().item())
        )
        decode_prefill_parity[f"pos_{t}"] = {
            "dynamic_o_flips": flips_dyn,
            "static_o_flips": flips_stat,
            "path_a_vs_b_o_flips": flips_ab,
            "cpp_vs_triton_o_flips": flips_cpp_tri,
            "lse_fp32_flips": lse_flips,
        }
        parity_hashes[f"decode_pos{t}_o"] = _sha256_tensor(o_dyn)
        parity_hashes[f"decode_pos{t}_lse"] = _sha256_tensor(lse_dyn)

    # --- Decode Benchmark: B in {1, 4, 8, 16}, S_q=1, S_kv in {16384, 32768} ---
    decode_results: dict[str, Any] = {}
    for S_kv in (16384, 32768):
        g_dec = torch.Generator(device="cpu").manual_seed(9000 + S_kv)
        B_max = 16
        qn_d_all = (torch.randn(B_max, 1, H, d_nope, generator=g_dec) * 0.15).to(torch.bfloat16).to(dev)
        qr_d_all = (torch.randn(B_max, 1, H, d_rope, generator=g_dec) * 0.15).to(torch.bfloat16).to(dev)
        ck_d_all = (torch.randn(B_max, S_kv, d_c, generator=g_dec) * 0.15).to(torch.bfloat16).to(dev)
        kr_d_all = (torch.randn(B_max, S_kv, d_rope, generator=g_dec) * 0.15).to(torch.bfloat16).to(dev)
        q_pos_d = torch.tensor([S_kv - 1], dtype=torch.int32, device=dev)

        o_b16_ref, lse_b16_ref = mla_absorbed_forward(
            qn_d_all, qr_d_all, ck_d_all, kr_d_all, wuk, wuv, q_pos=q_pos_d, s_split=s_split, is_causal=True
        )
        parity_hashes[f"decode_B16_Skv{S_kv}_row0_o"] = _sha256_tensor(o_b16_ref[:1])
        parity_hashes[f"decode_B16_Skv{S_kv}_row0_lse"] = _sha256_tensor(lse_b16_ref[:1])

        for B_cur in (1, 4, 8, 16):
            qn_b = qn_d_all[:B_cur].contiguous()
            qr_b = qr_d_all[:B_cur].contiguous()
            ck_b = ck_d_all[:B_cur].contiguous()
            kr_b = kr_d_all[:B_cur].contiguous()

            o_cur, lse_cur = mla_absorbed_forward(
                qn_b, qr_b, ck_b, kr_b, wuk, wuv, q_pos=q_pos_d, s_split=s_split, is_causal=True
            )
            o_cur_tri, lse_cur_tri = mla_absorbed_forward(
                qn_b, qr_b, ck_b, kr_b, wuk, wuv, q_pos=q_pos_d, s_split=s_split, is_causal=True, backend="triton"
            )
            batch_o_flips = int((o_cur.view(torch.uint16) != o_b16_ref[:B_cur].view(torch.uint16)).sum().item())
            batch_lse_flips = int((lse_cur.view(torch.uint32) != lse_b16_ref[:B_cur].view(torch.uint32)).sum().item())
            cpp_tri_dec_flips = (
                int((o_cur.view(torch.uint16) != o_cur_tri.view(torch.uint16)).sum().item())
                + int((lse_cur.view(torch.uint32) != lse_cur_tri.view(torch.uint32)).sum().item())
            )

            def ours_dec_call(qn_=qn_b, qr_=qr_b, ck_=ck_b, kr_=kr_b, qp_=q_pos_d):
                return mla_absorbed_forward(qn_, qr_, ck_, kr_, wuk, wuv, q_pos=qp_, s_split=s_split, is_causal=True)

            def triton_dec_call(qn_=qn_b, qr_=qr_b, ck_=ck_b, kr_=kr_b, qp_=q_pos_d):
                return mla_absorbed_forward(
                    qn_, qr_, ck_, kr_, wuk, wuv, q_pos=qp_, s_split=s_split, is_causal=True, backend="triton"
                )

            def unsplit_dec_call(qn_=qn_b, qr_=qr_b, ck_=ck_b, kr_=kr_b, qp_=q_pos_d, sp_=S_kv):
                return mla_absorbed_forward(qn_, qr_, ck_, kr_, wuk, wuv, q_pos=qp_, s_split=sp_, is_causal=True)

            ours_us = bench_cold_ms(ours_dec_call, n_warm=5, n_rep=20) * 1e3
            triton_us = bench_cold_ms(triton_dec_call, n_warm=4, n_rep=15) * 1e3
            unsplit_us = bench_cold_ms(unsplit_dec_call, n_warm=5, n_rep=20) * 1e3

            # Uncompressed decode roofline wall (only for B <= 4 so we don't OOM 16 * 32K * 128 * 192!)
            uncomp_dec_us = None
            if B_cur <= 4:
                def uncomp_dec(qn_=qn_b, qr_=qr_b, ck_=ck_b, kr_=kr_b, b_=B_cur, skv_=S_kv):
                    with torch.no_grad():
                        c2 = ck_.reshape(b_ * skv_, d_c)
                        kn = torch.matmul(c2, wuk.reshape(H * d_nope, d_c).t()).view(b_, skv_, H, d_nope)
                        v = torch.matmul(c2, wuv.reshape(H * d_v, d_c).t()).view(b_, skv_, H, d_v)
                        q_f = torch.cat([qn_, qr_], dim=-1).transpose(1, 2)
                        k_f = torch.cat([kn, kr_.unsqueeze(2).expand(b_, skv_, H, d_rope)], dim=-1).transpose(1, 2)
                        return F.scaled_dot_product_attention(q_f, k_f, v.transpose(1, 2), is_causal=False, scale=sm_scale)
                uncomp_dec_us = bench_cold_ms(uncomp_dec, n_warm=3, n_rep=10) * 1e3

            decode_results[f"B{B_cur}_Skv{S_kv}"] = {
                "B": B_cur,
                "S_kv": S_kv,
                "ours_split2048_us": round(ours_us, 2),
                "triton_split2048_us": round(triton_us, 2),
                "unsplit_absorbed_us": round(unsplit_us, 2),
                "uncomp_decode_us": round(uncomp_dec_us, 2) if uncomp_dec_us is not None else None,
                "cpp_vs_triton_speedup": round(triton_us / ours_us, 3),
                "speedup_vs_unsplit": round(unsplit_us / ours_us, 3),
                "triton_speedup_vs_unsplit": round(unsplit_us / triton_us, 3),
                "speedup_vs_uncomp": round(uncomp_dec_us / ours_us, 2) if uncomp_dec_us is not None else None,
                "batch_invariance_o_flips": batch_o_flips,
                "batch_invariance_lse_flips": batch_lse_flips,
                "cpp_vs_triton_flips": cpp_tri_dec_flips,
            }

    # --- GPU Gradient Fidelity vs Exact FP64 Oracle (H=16, d_nope=128, d_rope=64, d_c=512, d_v=128, S=512) ---
    S_g, H_g = 512, 16
    qn_g0 = qn_all[:, :S_g, :H_g].contiguous()
    qr_g0 = qr_all[:, :S_g, :H_g].contiguous()
    ck_g0 = ck_all[:, :S_g].contiguous()
    kr_g0 = kr_all[:, :S_g].contiguous()
    wuk_g0 = wuk[:H_g].contiguous()
    wuv_g0 = wuv[:H_g].contiguous()
    do_g0 = do_all[:, :S_g, :H_g].contiguous()

    qn_a = qn_g0.clone().requires_grad_(True)
    qr_a = qr_g0.clone().requires_grad_(True)
    ck_a = ck_g0.clone().requires_grad_(True)
    kr_a = kr_g0.clone().requires_grad_(True)
    wuk_a = wuk_g0.clone().requires_grad_(True)
    wuv_a = wuv_g0.clone().requires_grad_(True)
    o_a = asymmetric_mla_attention(qn_a, qr_a, ck_a, kr_a, wuk_a, wuv_a, sm_scale=sm_scale, s_split=256, is_causal=True)
    o_a.backward(do_g0)

    qn64 = qn_g0.double().requires_grad_(True)
    qr64 = qr_g0.double().requires_grad_(True)
    ck64 = ck_g0.double().requires_grad_(True)
    kr64 = kr_g0.double().requires_grad_(True)
    wuk64 = wuk_g0.double().requires_grad_(True)
    wuv64 = wuv_g0.double().requires_grad_(True)
    kn64 = torch.einsum("bsd,hnd->bshn", ck64, wuk64)
    v64 = torch.einsum("bsd,hvd->bshv", ck64, wuv64)
    q64 = torch.cat([qn64, qr64], dim=-1).transpose(1, 2)
    k64 = torch.cat([kn64, kr64.unsqueeze(2).expand(1, S_g, H_g, d_rope)], dim=-1).transpose(1, 2)
    scores64 = torch.matmul(q64, k64.transpose(-1, -2)) * sm_scale
    cmask = torch.tril(torch.ones((S_g, S_g), dtype=torch.bool, device=dev))
    scores64 = scores64.masked_fill(~cmask[None, None], float("-inf"))
    o64 = torch.matmul(torch.softmax(scores64, dim=-1), v64.transpose(1, 2)).transpose(1, 2)
    o64.backward(do_g0.double())

    grad_cosines: dict[str, float] = {}
    for gname, ga, g64 in (
        ("dq_nope", qn_a.grad, qn64.grad),
        ("dq_rope", qr_a.grad, qr64.grad),
        ("dc_kv", ck_a.grad, ck64.grad),
        ("dk_rope", kr_a.grad, kr64.grad),
        ("dw_uk", wuk_a.grad, wuk64.grad),
        ("dw_uv", wuv_a.grad, wuv64.grad),
    ):
        cos = float(F.cosine_similarity(ga.double().reshape(1, -1), g64.double().reshape(1, -1)).item())
        grad_cosines[gname] = round(cos, 6)

    # --- CUDA 256-Expert Top-8 MoE CheckpointError Reproduction vs MoETopKReplayTape Fix ---
    torch.manual_seed(77)
    D_m, E_m, K_m, S_m = 256, 256, 8, 256
    H_m, dn_m, dr_m, dc_m, dv_m = 8, 32, 16, 64, 32
    w_qn = nn.Parameter((torch.randn(H_m * dn_m, D_m, device=dev) * 0.06).to(torch.bfloat16))
    w_qr = nn.Parameter((torch.randn(H_m * dr_m, D_m, device=dev) * 0.06).to(torch.bfloat16))
    w_dkv = nn.Parameter((torch.randn(dc_m, D_m, device=dev) * 0.06).to(torch.bfloat16))
    w_kr = nn.Parameter((torch.randn(dr_m, D_m, device=dev) * 0.06).to(torch.bfloat16))
    w_uk_m = nn.Parameter((torch.randn(H_m, dn_m, dc_m, device=dev) * 0.12).to(torch.bfloat16))
    w_uv_m = nn.Parameter((torch.randn(H_m, dv_m, dc_m, device=dev) * 0.12).to(torch.bfloat16))
    w_o_m = nn.Parameter((torch.randn(D_m, H_m * dv_m, device=dev) * 0.06).to(torch.bfloat16))
    rn1 = nn.Parameter(torch.ones(D_m, dtype=torch.bfloat16, device=dev))
    rn2 = nn.Parameter(torch.ones(D_m, dtype=torch.bfloat16, device=dev))
    w_r = nn.Parameter((torch.randn(E_m, D_m, device=dev) * 0.06).to(torch.bfloat16))
    w_e1 = nn.Parameter((torch.randn(E_m, 64, D_m, device=dev) * 0.06).to(torch.bfloat16))
    w_e2 = nn.Parameter((torch.randn(E_m, D_m, 64, device=dev) * 0.06).to(torch.bfloat16))
    x_m = (torch.randn(1, S_m, D_m, device=dev) * 0.5).to(torch.bfloat16).requires_grad_(True)

    def run_moe_block(inp, cache_t, moe_t, broken_state):
        h1 = batch_invariant_rmsnorm(inp, rn1)
        is_rec = moe_t.is_replaying(0) if moe_t is not None else False
        qn_l = asymmetric_linear(h1, w_qn, use_invariant_fwd=not is_rec).view(1, S_m, H_m, dn_m)
        qr_l = asymmetric_linear(h1, w_qr, use_invariant_fwd=not is_rec).view(1, S_m, H_m, dr_m)
        ck_l = asymmetric_linear(h1, w_dkv, use_invariant_fwd=not is_rec)
        kr_l = asymmetric_linear(h1, w_kr, use_invariant_fwd=not is_rec)
        if broken_state is not None:
            c_idx = broken_state["calls"]
            broken_state["calls"] = c_idx + 1
            if c_idx == 0:
                o_l = asymmetric_mla_attention(qn_l, qr_l, ck_l, kr_l, w_uk_m, w_uv_m, s_split=64)
            else:
                kn_l = torch.einsum("bsd,hnd->bshn", ck_l, w_uk_m)
                v_l = torch.einsum("bsd,hvd->bshv", ck_l, w_uv_m)
                qf = torch.cat([qn_l, qr_l], dim=-1).transpose(1, 2)
                kf = torch.cat([kn_l, kr_l.unsqueeze(2).expand(1, S_m, H_m, dr_m)], dim=-1).transpose(1, 2)
                o_l = F.scaled_dot_product_attention(qf, kf, v_l.transpose(1, 2), is_causal=True).transpose(1, 2)
        else:
            o_l = asymmetric_mla_attention(qn_l, qr_l, ck_l, kr_l, w_uk_m, w_uv_m, s_split=64, cache_tape=cache_t, layer_id=0)
        xm = inp + asymmetric_linear(o_l.reshape(1, S_m, H_m * dv_m), w_o_m, use_invariant_fwd=not is_rec)
        h2 = batch_invariant_rmsnorm(xm, rn2)
        rl = asymmetric_linear(h2, w_r, use_invariant_fwd=not is_rec)
        rp = F.softmax(rl.float(), dim=-1)
        if moe_t is not None:
            tidx = moe_t.record_or_replay(0, rl, K_m)
        else:
            _, tidx = torch.topk(rl.detach(), k=K_m, dim=-1, sorted=True)
        tw = torch.gather(rp, dim=-1, index=tidx)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        hf = h2.reshape(S_m, D_m)
        iflat = tidx.reshape(S_m, K_m)
        wflat = tw.reshape(S_m, K_m)
        out_f = torch.zeros_like(hf)
        for e in range(E_m):
            m_e = iflat == e
            if m_e.any():
                tids, sids = m_e.nonzero(as_tuple=True)
                ye = F.linear(F.silu(F.linear(hf.index_select(0, tids), w_e1[e])), w_e2[e])
                out_f = out_f.index_add(0, tids, ye * wflat[tids, sids].to(ye.dtype).unsqueeze(-1))
        return xm + out_f.view(1, S_m, D_m)

    broken_raised = False
    try:
        st = {"calls": 0}
        yb = checkpoint(lambda z: run_moe_block(z, None, None, st), x_m, use_reentrant=False)
        yb.float().sum().backward()
    except CheckpointError:
        broken_raised = True

    ct = MLAPrimalCacheTape()
    mt = MoETopKReplayTape(num_experts=E_m)
    x_m2 = x_m.detach().clone().requires_grad_(True)
    yf = checkpoint(lambda z: run_moe_block(z, ct, mt, None), x_m2, use_reentrant=False)
    tape_bytes_per_tok = mt.nbytes() / S_m
    yf.float().sum().backward()
    fixed_ok = x_m2.grad is not None and bool(torch.isfinite(x_m2.grad).all().item())

    return {
        "device": dev_name,
        "cc": cc_str,
        "sdpa_bwd_backend": sdpa_bwd_backend,
        "flash_mla_cuda_meta": flash_mla_cuda_meta,
        "prefill": prefill_results,
        "decode": decode_results,
        "decode_prefill_parity": decode_prefill_parity,
        "grad_cosines_vs_fp64": grad_cosines,
        "moe_256_checkpoint_test": {
            "checkpoint_error_without_replay": broken_raised,
            "zero_errors_with_replay": fixed_ok,
            "tape_bytes_per_tok_layer": tape_bytes_per_tok,
        },
        "parity_hashes": parity_hashes,
    }


@app.function(gpu="H100", timeout=600)
def run_part_a_h100() -> dict[str, Any]:
    return _run_part_a_on_gpu()


@app.function(gpu="B200", timeout=600)
def run_part_a_b200() -> dict[str, Any]:
    return _run_part_a_on_gpu()


# ==============================================================================
# Part (b): Cross-Chip `H100 Decode Sampler -> B200 Asymmetric Trainer` 30-Step GRPO
# ==============================================================================


def _build_rl_mla_moe_model(device: Any):
    """4-layer MLA (H=8, d_nope=64, d_rope=64, d_c=128, d_v=64, D=256) + Top-8-of-64 SwiGLU MoE transformer."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    from fleet_invariant_ops.mla import (
        MLAPrimalCacheTape,
        MoETopKReplayTape,
        asymmetric_linear,
        asymmetric_log_softmax,
        asymmetric_mla_attention,
        mla_absorbed_forward,
    )
    from fleet_invariant_ops.moe import batch_invariant_grouped_moe_swiglu
    from fleet_invariant_ops.ops import batch_invariant_linear
    from fleet_invariant_ops.reductions import (
        batch_invariant_log_softmax,
        batch_invariant_rmsnorm,
        batch_invariant_softmax,
    )

    class _AsymmetricSoftmaxFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, dim: int, use_inv: bool) -> torch.Tensor:
            with torch.no_grad():
                out = batch_invariant_softmax(x, dim=dim) if use_inv else F.softmax(x, dim=dim)
            ctx.save_for_backward(out)
            ctx.dim = dim
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (probs,) = ctx.saved_tensors
            dot = (grad_out * probs).sum(dim=ctx.dim, keepdim=True)
            return probs * (grad_out - dot), None, None

    class _AsymmetricGroupedMoEFn(torch.autograd.Function):
        """Fleet-invariant primal `batch_invariant_grouped_moe_swiglu` + unconstrained PyTorch backward."""

        @staticmethod
        def forward(ctx, h2, topk_idx, topk_w, gate_up_w, down_w, use_inv: bool):
            with torch.no_grad():
                if use_inv:
                    out = batch_invariant_grouped_moe_swiglu(h2, topk_idx, topk_w, gate_up_w, down_w)
                else:
                    B, S, D = h2.shape
                    K = topk_idx.shape[-1]
                    hf = h2.reshape(B * S, D)
                    flat_e = topk_idx.reshape(-1)
                    wflat = topk_w.reshape(-1).to(h2.dtype)
                    sorted_e, perm = torch.sort(flat_e, stable=True)
                    counts = torch.bincount(sorted_e, minlength=gate_up_w.shape[0]).tolist()
                    tids_all = perm // K
                    out_f = torch.zeros_like(hf)
                    I_dim = down_w.shape[2]
                    off = 0
                    for e, cnt in enumerate(counts):
                        if cnt == 0:
                            continue
                        tids = tids_all[off : off + cnt]
                        s_perm = perm[off : off + cnt]
                        gu = F.linear(hf.index_select(0, tids), gate_up_w[e])
                        act = F.silu(gu[:, :I_dim].float()).to(h2.dtype) * gu[:, I_dim:]
                        ye = F.linear(act, down_w[e])
                        out_f.index_add_(0, tids, ye * wflat.index_select(0, s_perm).unsqueeze(-1))
                        off += cnt
                    out = out_f.view(B, S, D)
            ctx.save_for_backward(h2, topk_idx, topk_w, gate_up_w, down_w)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            h2, topk_idx, topk_w, gate_up_w, down_w = ctx.saved_tensors
            B, S, D = h2.shape
            K = topk_idx.shape[-1]
            I_dim = down_w.shape[2]
            hf = h2.reshape(B * S, D)
            dof = grad_out.reshape(B * S, D)
            flat_e = topk_idx.reshape(-1)
            wflat_1d = topk_w.reshape(-1)

            sorted_e, perm = torch.sort(flat_e, stable=True)
            counts = torch.bincount(sorted_e, minlength=gate_up_w.shape[0]).tolist()
            tids_all = perm // K

            grad_h = torch.zeros_like(hf)
            grad_tw_1d = torch.zeros_like(wflat_1d)
            grad_gu = torch.zeros_like(gate_up_w)
            grad_dn = torch.zeros_like(down_w)

            off = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                tids = tids_all[off : off + cnt]
                s_perm = perm[off : off + cnt]
                xe = hf.index_select(0, tids).detach().requires_grad_(True)
                we = wflat_1d.index_select(0, s_perm).detach().requires_grad_(True)
                gue_w = gate_up_w[e].detach().requires_grad_(True)
                dne_w = down_w[e].detach().requires_grad_(True)
                with torch.enable_grad():
                    gu = F.linear(xe, gue_w)
                    act = F.silu(gu[:, :I_dim].float()).to(h2.dtype) * gu[:, I_dim:]
                    ye = F.linear(act, dne_w) * we.to(h2.dtype).unsqueeze(-1)
                gx, gw, ggu, gdn = torch.autograd.grad(
                    ye, (xe, we, gue_w, dne_w), dof.index_select(0, tids),
                )
                grad_h.index_add_(0, tids, gx)
                grad_tw_1d[s_perm] = gw
                grad_gu[e] = ggu
                grad_dn[e] = gdn
                off += cnt

            return grad_h.view(B, S, D), None, grad_tw_1d.view(B, S, K), grad_gu, grad_dn, None

    class MLAMoELayer(nn.Module):
        def __init__(
            self,
            layer_id: int,
            D: int = 256,
            H: int = 8,
            d_nope: int = 64,
            d_rope: int = 64,
            d_c: int = 128,
            d_v: int = 64,
            E: int = 64,
            top_k: int = 8,
            d_ffn: int = 64,
        ):
            super().__init__()
            self.layer_id = layer_id
            self.D, self.H, self.d_nope, self.d_rope, self.d_c, self.d_v = D, H, d_nope, d_rope, d_c, d_v
            self.E, self.top_k = E, top_k
            s_d = 1.0 / math.sqrt(D)
            self.w_q_nope = nn.Parameter(torch.randn(H * d_nope, D) * s_d)
            self.w_q_rope = nn.Parameter(torch.randn(H * d_rope, D) * s_d)
            self.w_dkv = nn.Parameter(torch.randn(d_c, D) * s_d)
            self.w_kr = nn.Parameter(torch.randn(d_rope, D) * s_d)
            self.w_uk = nn.Parameter(torch.randn(H, d_nope, d_c) * (1.0 / math.sqrt(d_c)))
            self.w_uv = nn.Parameter(torch.randn(H, d_v, d_c) * (1.0 / math.sqrt(d_c)))
            self.w_o = nn.Parameter(torch.randn(D, H * d_v) * (1.0 / math.sqrt(H * d_v)))
            self.norm1 = nn.Parameter(torch.ones(D))
            self.norm2 = nn.Parameter(torch.ones(D))
            self.router = nn.Parameter(torch.randn(E, D) * s_d)
            self.exp_gate_up = nn.Parameter(torch.randn(E, 2 * d_ffn, D) * s_d)
            self.exp_down = nn.Parameter(torch.randn(E, D, d_ffn) * (1.0 / math.sqrt(d_ffn)))

        def decode_step(self, h: torch.Tensor, c_cache: torch.Tensor, kr_cache: torch.Tensor, start_pos: int) -> torch.Tensor:
            B, cur_s, _ = h.shape
            h1 = batch_invariant_rmsnorm(h, self.norm1)
            qn = batch_invariant_linear(h1, self.w_q_nope).view(B, cur_s, self.H, self.d_nope)
            qr = batch_invariant_linear(h1, self.w_q_rope).view(B, cur_s, self.H, self.d_rope)
            ck = batch_invariant_linear(h1, self.w_dkv)
            kr = batch_invariant_linear(h1, self.w_kr)
            c_cache[:, start_pos : start_pos + cur_s] = ck
            kr_cache[:, start_pos : start_pos + cur_s] = kr

            q_pos = torch.arange(start_pos, start_pos + cur_s, device=h.device, dtype=torch.int32)
            o_attn, _ = mla_absorbed_forward(
                qn, qr, c_cache[:, : start_pos + cur_s], kr_cache[:, : start_pos + cur_s],
                self.w_uk, self.w_uv, q_pos=q_pos, s_split=64, is_causal=True,
            )
            x_mid = h + batch_invariant_linear(o_attn.reshape(B, cur_s, self.H * self.d_v), self.w_o)
            h2 = batch_invariant_rmsnorm(x_mid, self.norm2)
            r_logits = batch_invariant_linear(h2, self.router)
            topk_vals, topk_idx = torch.topk(r_logits, k=self.top_k, dim=-1, sorted=True)
            topk_w = batch_invariant_softmax(topk_vals.float(), dim=-1)
            moe_out = batch_invariant_grouped_moe_swiglu(h2, topk_idx, topk_w, self.exp_gate_up, self.exp_down)
            return x_mid + moe_out

        def train_forward(self, h: torch.Tensor, *, mode: str, cache_tape: MLAPrimalCacheTape | None, moe_tape: MoETopKReplayTape | None) -> torch.Tensor:
            B, S, _ = h.shape
            is_ours = mode == "ours_asymmetric_mla"
            is_rec = moe_tape.is_replaying(self.layer_id) if moe_tape is not None else False
            inv_fwd = is_ours and (not is_rec)

            h1 = batch_invariant_rmsnorm(h, self.norm1) if is_ours else F.rms_norm(h, (self.D,), self.norm1)
            qn = asymmetric_linear(h1, self.w_q_nope, use_invariant_fwd=inv_fwd).view(B, S, self.H, self.d_nope)
            qr = asymmetric_linear(h1, self.w_q_rope, use_invariant_fwd=inv_fwd).view(B, S, self.H, self.d_rope)
            ck = asymmetric_linear(h1, self.w_dkv, use_invariant_fwd=inv_fwd)
            kr = asymmetric_linear(h1, self.w_kr, use_invariant_fwd=inv_fwd)

            if is_ours:
                o_attn = asymmetric_mla_attention(
                    qn, qr, ck, kr, self.w_uk, self.w_uv,
                    s_split=64, is_causal=True, cache_tape=cache_tape, layer_id=self.layer_id,
                )
            else:
                c2 = ck.reshape(B * S, self.d_c)
                kn = torch.matmul(c2, self.w_uk.reshape(self.H * self.d_nope, self.d_c).t()).view(B, S, self.H, self.d_nope)
                v = torch.matmul(c2, self.w_uv.reshape(self.H * self.d_v, self.d_c).t()).view(B, S, self.H, self.d_v)
                qf = torch.cat([qn, qr], dim=-1).transpose(1, 2)
                kf = torch.cat([kn, kr.unsqueeze(2).expand(B, S, self.H, self.d_rope)], dim=-1).transpose(1, 2)
                o_attn = F.scaled_dot_product_attention(qf, kf, v.transpose(1, 2), is_causal=True).transpose(1, 2)

            x_mid = h + asymmetric_linear(o_attn.reshape(B, S, self.H * self.d_v), self.w_o, use_invariant_fwd=inv_fwd)
            h2 = batch_invariant_rmsnorm(x_mid, self.norm2) if is_ours else F.rms_norm(x_mid, (self.D,), self.norm2)
            r_logits = asymmetric_linear(h2, self.router, use_invariant_fwd=inv_fwd)
            if moe_tape is not None:
                topk_idx = moe_tape.record_or_replay(self.layer_id, r_logits, self.top_k)
            else:
                _, topk_idx = torch.topk(r_logits.detach(), k=self.top_k, dim=-1, sorted=True)
            topk_logits = torch.gather(r_logits, dim=-1, index=topk_idx)
            topk_w = _AsymmetricSoftmaxFn.apply(topk_logits.float(), -1, inv_fwd)
            moe_out = _AsymmetricGroupedMoEFn.apply(h2, topk_idx, topk_w, self.exp_gate_up, self.exp_down, inv_fwd)
            return x_mid + moe_out

    class MLAMoETransformer(nn.Module):
        def __init__(self, n_layers: int = 4, D: int = 256, vocab_size: int = 256):
            super().__init__()
            self.D = D
            self.vocab_size = vocab_size
            self.embed = nn.Embedding(vocab_size, D)
            self.layers = nn.ModuleList([MLAMoELayer(i, D=D) for i in range(n_layers)])
            self.final_norm = nn.Parameter(torch.ones(D))
            self.lm_head = nn.Parameter(torch.randn(vocab_size, D) * (1.0 / math.sqrt(D)))

        @torch.no_grad()
        def sample_rollouts(self, prompt_ids: torch.Tensor, n_gen: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
            B, L_p = prompt_ids.shape
            S_tot = L_p + n_gen
            c_caches = [torch.zeros(B, S_tot, lyr.d_c, dtype=torch.bfloat16, device=prompt_ids.device) for lyr in self.layers]
            kr_caches = [torch.zeros(B, S_tot, lyr.d_rope, dtype=torch.bfloat16, device=prompt_ids.device) for lyr in self.layers]

            def _step(toks: torch.Tensor, start_pos: int) -> torch.Tensor:
                h = self.embed(toks)
                for li, lyr in enumerate(self.layers):
                    h = lyr.decode_step(h, c_caches[li], kr_caches[li], start_pos)
                hf = batch_invariant_rmsnorm(h, self.final_norm)
                logits = batch_invariant_linear(hf, self.lm_head)
                return batch_invariant_log_softmax(logits.float(), dim=-1)

            gen = torch.Generator(device=prompt_ids.device).manual_seed(seed)
            lp = _step(prompt_ids, 0)[:, -1, :]  # [B, V]
            probs = torch.exp(lp)
            next_tok = torch.multinomial(probs, num_samples=1, generator=gen)  # [B, 1]
            gen_toks = [next_tok]
            chosen_lps = [lp.gather(-1, next_tok)]

            for t in range(n_gen - 1):
                lp_t = _step(next_tok, L_p + t)[:, 0, :]
                probs_t = torch.exp(lp_t)
                next_tok = torch.multinomial(probs_t, num_samples=1, generator=gen)
                gen_toks.append(next_tok)
                chosen_lps.append(lp_t.gather(-1, next_tok))

            seq_ids = torch.cat([prompt_ids, *gen_toks], dim=1)
            lp_mat = torch.cat(chosen_lps, dim=1)  # [B, n_gen] FP32
            return seq_ids, lp_mat

        def trainer_logprobs(self, seq_ids: torch.Tensor, l_prompt: int, mode: str) -> torch.Tensor:
            is_ours = mode == "ours_asymmetric_mla"
            cache_tape = MLAPrimalCacheTape() if is_ours else None
            moe_tape = MoETopKReplayTape(num_experts=64) if is_ours else None
            h = self.embed(seq_ids[:, :-1])
            for lyr in self.layers:
                if is_ours:
                    h = checkpoint(
                        lambda inp, layer=lyr: layer.train_forward(inp, mode=mode, cache_tape=cache_tape, moe_tape=moe_tape),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = lyr.train_forward(h, mode=mode, cache_tape=None, moe_tape=None)
            hf = batch_invariant_rmsnorm(h, self.final_norm) if is_ours else F.rms_norm(h, (self.D,), self.final_norm)
            logits = asymmetric_linear(hf, self.lm_head, use_invariant_fwd=is_ours)
            lp = asymmetric_log_softmax(logits.float(), dim=-1) if is_ours else F.log_softmax(logits.float(), dim=-1)
            target = seq_ids[:, l_prompt:]
            return lp[:, l_prompt - 1 :, :].gather(-1, target.unsqueeze(-1)).squeeze(-1)

    torch.manual_seed(2026)
    return MLAMoETransformer().to(dtype=torch.bfloat16, device=device)


def _pack_state_dict(sd: dict[str, Any]) -> bytes:
    import torch

    buf = io.BytesIO()
    cpu_sd = {k: v.detach().cpu() for k, v in sd.items()}
    torch.save(cpu_sd, buf)
    return buf.getvalue()


def _unpack_state_dict(raw: bytes, device: Any) -> dict[str, Any]:
    import torch

    return torch.load(io.BytesIO(raw), map_location=device, weights_only=True)


def _send_weights(q: Any, arm: str, step: int, raw: bytes, chunk_bytes: int = 768 * 1024) -> None:
    n_parts = (len(raw) + chunk_bytes - 1) // chunk_bytes
    items = [
        {
            "arm": arm,
            "step": step,
            "idx": idx,
            "n_parts": n_parts,
            "data": raw[idx * chunk_bytes : (idx + 1) * chunk_bytes],
        }
        for idx in range(n_parts)
    ]
    q.put_many(items)


def _recv_weights(q: Any, arm: str, step: int) -> bytes:
    first = q.get(timeout=300)
    assert first["arm"] == arm and first["step"] == step and first["idx"] == 0
    n_parts = first["n_parts"]
    parts = [first["data"]]
    while len(parts) < n_parts:
        batch = q.get_many(n_parts - len(parts), block=True, timeout=300)
        for part in batch:
            expected = len(parts)
            assert part["arm"] == arm and part["step"] == step and part["idx"] == expected
            parts.append(part["data"])
    return b"".join(parts)


@app.function(gpu="H100", timeout=600)
def run_part_b_h100_sampler(
    q_weights_name: str,
    q_rollouts_name: str,
    n_steps: int,
    b_prompts: int,
    g_group: int,
    l_prompt: int,
    n_gen: int,
) -> dict[str, Any]:
    import torch

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio

    dev = torch.device("cuda:0")
    fio.init_fleet_invariant_ops(dev)
    q_w = modal.Queue.from_name(q_weights_name, create_if_missing=True)
    q_r = modal.Queue.from_name(q_rollouts_name, create_if_missing=True)

    model = _build_rl_mla_moe_model(dev)
    b_roll = b_prompts * g_group

    # Fixed prompt set (4 distinct target modulo classes 0, 1, 2, 3)
    g_p = torch.Generator(device="cpu").manual_seed(31415)
    base_prompts = torch.randint(0, 256, (b_prompts, l_prompt), generator=g_p)
    for i in range(b_prompts):
        base_prompts[i, -1] = (i % 4) + 4 * int(base_prompts[i, -1].item() // 4)
    prompt_ids = base_prompts.repeat_interleave(g_group, dim=0).to(dev)

    arm_stats: dict[str, Any] = {}
    for arm in ("ours_asymmetric_mla", "stock_uncompressed_mla"):
        sample_ms_list: list[float] = []
        for step in range(n_steps):
            raw_w = _recv_weights(q_w, arm, step)
            model.load_state_dict(_unpack_state_dict(raw_w, dev))
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            seq_ids, lp_mat = model.sample_rollouts(prompt_ids, n_gen=n_gen, seed=10000 + step)
            torch.cuda.synchronize(dev)
            sample_ms = (time.perf_counter() - t0) * 1e3
            sample_ms_list.append(sample_ms)
            q_r.put({
                "arm": arm,
                "step": step,
                "seq_ids": seq_ids.cpu().to(torch.int16).numpy().tobytes(),
                "sampler_lps": lp_mat.cpu().view(torch.uint32).numpy().tobytes(),
                "sample_ms": sample_ms,
            })
        arm_stats[arm] = {
            "median_sample_ms": round(statistics.median(sample_ms_list), 2),
            "b_roll": b_roll,
        }

    return {"sampler_device": torch.cuda.get_device_name(0), "arms": arm_stats}


@app.function(gpu="B200", timeout=600)
def run_part_b_b200_trainer(
    q_weights_name: str,
    q_rollouts_name: str,
    n_steps: int,
    b_prompts: int,
    g_group: int,
    l_prompt: int,
    n_gen: int,
) -> dict[str, Any]:
    import numpy as np
    import torch

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio

    dev = torch.device("cuda:0")
    fio.init_fleet_invariant_ops(dev)
    q_w = modal.Queue.from_name(q_weights_name, create_if_missing=True)
    q_r = modal.Queue.from_name(q_rollouts_name, create_if_missing=True)

    b_roll = b_prompts * g_group
    s_tot = l_prompt + n_gen
    arms_out: dict[str, Any] = {}

    for arm in ("ours_asymmetric_mla", "stock_uncompressed_mla"):
        model = _build_rl_mla_moe_model(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.0)

        step_records: list[dict[str, Any]] = []
        total_tokens = 0
        total_flips = 0

        for step in range(n_steps):
            t_step0 = time.perf_counter()
            _send_weights(q_w, arm, step, _pack_state_dict(model.state_dict()))

            roll = q_r.get(timeout=300)
            assert roll["arm"] == arm and roll["step"] == step
            seq_np = np.frombuffer(roll["seq_ids"], dtype=np.int16).reshape(b_roll, s_tot).copy()
            samp_u32 = np.frombuffer(roll["sampler_lps"], dtype=np.uint32).reshape(b_roll, n_gen).copy()
            seq_ids = torch.from_numpy(seq_np).to(dtype=torch.int64, device=dev)
            sampler_lps = torch.from_numpy(samp_u32).view(torch.float32).to(dev)

            # Verifiable rule reward: fraction of generated tokens whose class (tok % 4) matches prompt's final token class
            target_cls = (seq_ids[:, l_prompt - 1] % 4).unsqueeze(1)  # [B_roll, 1]
            gen_toks = seq_ids[:, l_prompt:]  # [B_roll, n_gen]
            rewards = (gen_toks % 4 == target_cls).float().mean(dim=1)  # [B_roll]

            # Group-relative advantages (GRPO)
            r_grp = rewards.view(b_prompts, g_group)
            adv_grp = (r_grp - r_grp.mean(dim=1, keepdim=True)) / (r_grp.std(dim=1, keepdim=True) + 1e-4)
            adv = adv_grp.view(b_roll, 1)

            torch.cuda.synchronize(dev)
            t_tr0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            trainer_lps = model.trainer_logprobs(seq_ids, l_prompt=l_prompt, mode=arm)

            # Exact FP32 bitwise parity & Schulman k3 KL(sampler || trainer)
            flips = int((trainer_lps.detach().contiguous().view(torch.uint32) != sampler_lps.contiguous().view(torch.uint32)).sum().item())
            diff = trainer_lps.detach() - sampler_lps
            # k3 estimator: E[exp(log p_tr - log p_s) - (log p_tr - log p_s) - 1] >= 0, exact 0.0 when diff == 0
            kl_k3 = float((torch.exp(diff) - diff - 1.0).mean().item())
            max_abs_lp_diff = float(diff.abs().max().item())

            # Pure on-policy policy gradient (GRPO)
            loss = -(adv * trainer_lps).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize(dev)
            train_ms = (time.perf_counter() - t_tr0) * 1e3
            step_ms = (time.perf_counter() - t_step0) * 1e3

            total_tokens += b_roll * n_gen
            total_flips += flips
            step_records.append({
                "step": step,
                "mean_reward": round(float(rewards.mean().item()), 4),
                "fp32_bit_flips": flips,
                "kl_k3": kl_k3,
                "max_abs_lp_diff": max_abs_lp_diff,
                "sample_ms": round(float(roll["sample_ms"]), 2),
                "train_ms": round(train_ms, 2),
                "step_ms": round(step_ms, 2),
            })

        arms_out[arm] = {
            "total_chosen_tokens": total_tokens,
            "total_fp32_bit_flips": total_flips,
            "flip_rate_pct": round(100.0 * total_flips / max(total_tokens, 1), 4),
            "max_kl_k3": max(r["kl_k3"] for r in step_records),
            "mean_kl_k3": statistics.mean(r["kl_k3"] for r in step_records),
            "reward_start": step_records[0]["mean_reward"],
            "reward_end": step_records[-1]["mean_reward"],
            "reward_max": max(r["mean_reward"] for r in step_records),
            "median_train_ms": round(statistics.median(r["train_ms"] for r in step_records), 2),
            "median_step_ms": round(statistics.median(r["step_ms"] for r in step_records), 2),
            "steps": step_records,
        }

    return {"trainer_device": torch.cuda.get_device_name(0), "arms": arms_out}


@app.local_entrypoint()
def main() -> None:
    t0_all = time.perf_counter()
    print("[Part A] Launching H100 (sm_90) and B200 (sm_100a) DeepSeek-V3 MLA probes in parallel...")
    h100_fut = run_part_a_h100.spawn()
    b200_fut = run_part_a_b200.spawn()
    res_h100 = h100_fut.get()
    res_b200 = b200_fut.get()

    # Cross-chip SHA-256 comparison (H100 == B200)
    cross_chip: dict[str, Any] = {}
    all_match = True
    for k, h_val in res_h100["parity_hashes"].items():
        b_val = res_b200["parity_hashes"].get(k)
        ok = h_val == b_val
        all_match = all_match and ok
        cross_chip[k] = {"h100": h_val[:16], "b200": (b_val[:16] if b_val else None), "match": ok}

    # Explicit H100 1-tok decode == B200 16K prefill verification summary
    print(f"\n[Part A] Done in {time.perf_counter() - t0_all:.1f}s")
    print(f"  H100 ({res_h100['device']}, {res_h100['cc']}, bwd={res_h100['sdpa_bwd_backend']})")
    print(f"  B200 ({res_b200['device']}, {res_b200['cc']}, bwd={res_b200['sdpa_bwd_backend']})")
    print(f"  Cross-chip SHA-256 parity: {sum(1 for v in cross_chip.values() if v['match'])}/{len(cross_chip)} EXACT MATCH")

    for label, res in (("H100", res_h100), ("B200", res_b200)):
        cu_meta = res["flash_mla_cuda_meta"]
        print(f"\n  === {label} DeepSeek-V3 MLA Prefill/Trainer (ms, cold-L2; C++ {cu_meta.get('arch_flag')}, zero_spills={cu_meta.get('all_zero_spills')}) ===")
        for sk, rv in res["prefill"].items():
            print(
                f"    {sk}: Uncomp(4F={rv['uncomp_4f_ms']}ms, 5F={rv['uncomp_5f_verl_ms']}ms, flips={rv['uncomp_bf16_flip_pct_vs_absorbed']}%) | "
                f"SymAbs(4F={rv['sym_absorbed_4f_ms']}ms) | "
                f"TritonFwd={rv['triton_fwd_ms']}ms (lat={rv['triton_latent_fwd_ms']}ms, {rv['triton_latent_tflops']}TF) | "
                f"OursC++(fwd={rv['ours_fwd_ms']}ms [lat={rv['ours_latent_fwd_ms']}ms, {rv['ours_latent_tflops']}TF, {rv['cpp_vs_triton_latent_speedup']}x], "
                f"bwd={rv['ours_bwd_ms']}ms, 4F={rv['ours_cached_4f_ms']}ms, "
                f"vsSymAbs4F={rv['speedup_vs_sym_absorbed_4f']}x, vsUncomp4F={rv['ratio_vs_uncomp_4f']}x, vsUncomp5F={rv['ratio_vs_uncomp_5f_verl']}x)"
            )
        print(f"  === {label} DeepSeek-V3 MLA Decode (us, cold-L2) ===")
        for dk, dv in res["decode"].items():
            print(
                f"    {dk}: OursC++={dv['ours_split2048_us']}us | TritonFixed={dv['triton_split2048_us']}us ({dv['cpp_vs_triton_speedup']}x) | "
                f"Unsplit={dv['unsplit_absorbed_us']}us (C++ {dv['speedup_vs_unsplit']}x, Tri {dv['triton_speedup_vs_unsplit']}x) | "
                f"Uncomp={dv['uncomp_decode_us']}us | flips(batch={dv['batch_invariance_o_flips']}, cpp_vs_tri={dv['cpp_vs_triton_flips']})"
            )
        print(f"  {label} grad cosines vs FP64: {res['grad_cosines_vs_fp64']}")
        print(f"  {label} 256-MoE CheckpointError test: {res['moe_256_checkpoint_test']}")

    # Part (b): Real Cross-Chip H100 Sampler -> B200 Asymmetric Trainer 30-Step GRPO Loop
    t0_b = time.perf_counter()
    run_id = int(time.time())
    qw_name = f"fio-mla-rl-w-{run_id}"
    qr_name = f"fio-mla-rl-r-{run_id}"
    n_steps, b_prompts, g_group, l_prompt, n_gen = 30, 4, 4, 64, 64
    print(f"\n[Part B] Launching Cross-Chip H100 Sampler -> B200 Trainer ({n_steps} GRPO steps x 2 arms)...")
    samp_fut = run_part_b_h100_sampler.spawn(qw_name, qr_name, n_steps, b_prompts, g_group, l_prompt, n_gen)
    trn_fut = run_part_b_b200_trainer.spawn(qw_name, qr_name, n_steps, b_prompts, g_group, l_prompt, n_gen)
    res_samp = samp_fut.get()
    res_trn = trn_fut.get()
    print(f"[Part B] Done in {time.perf_counter() - t0_b:.1f}s")

    for arm_name, a_dat in res_trn["arms"].items():
        print(
            f"  Arm {arm_name}: flips={a_dat['total_fp32_bit_flips']}/{a_dat['total_chosen_tokens']} "
            f"({a_dat['flip_rate_pct']}%), max_KL={a_dat['max_kl_k3']:.3e}, "
            f"reward {a_dat['reward_start']:.3f} -> {a_dat['reward_end']:.3f} (max {a_dat['reward_max']:.3f}), "
            f"median_train={a_dat['median_train_ms']}ms, median_step={a_dat['median_step_ms']}ms"
        )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_seconds": round(time.perf_counter() - t0_all, 2),
        "part_a_deepseek_v3_mla": {
            "h100": res_h100,
            "b200": res_b200,
            "cross_chip_sha256_parity": {
                "all_exact_match": all_match,
                "checks": cross_chip,
            },
        },
        "part_b_crosschip_h100_to_b200_grpo_30steps": {
            "config": {
                "n_steps": n_steps,
                "b_prompts": b_prompts,
                "g_group": g_group,
                "b_roll": b_prompts * g_group,
                "l_prompt": l_prompt,
                "n_gen": n_gen,
                "model": "4L_MLA(H=8,dn=64,dr=64,dc=128,dv=64,D=256)+SwiGLUMoE(E=64,k=8,dffn=64)",
            },
            "sampler": res_samp,
            "trainer": res_trn,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete silicon results to {OUT_JSON}")
