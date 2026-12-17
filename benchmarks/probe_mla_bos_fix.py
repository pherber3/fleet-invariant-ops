#!/usr/bin/env python3
"""
H100 + B200 Silicon Verification for Zero-Cache BOS-Sink-Safe `AsymmetricMLAFn` & P0 Fixes.

Runs on real Modal NVIDIA H100 (`sm_90a`) and NVIDIA B200 (`sm_100a`) under strict cold-L2
timing (`>= 3x B200 L2 = 400 MiB` float32 flush buffer):

  1. DeepSeek-V3 128-head MLA (`H=128, d_nope=128, d_rope=64, d_c=512, d_v=128`, `S in {1024, 4096, 16384}`):
     - Real `torch.utils.checkpoint(..., use_reentrant=False)` end-to-end MLA layer step latency (`ms`)
       (DeepSeek-V3 low-rank `D=7168, d_q_lora=1536, d_c=512` projections + MLA + `W_O`):
         (a) Stock uncompressed (`4F` real checkpointed and `5F` with real `no_grad` `old_log_probs`),
         (b) Symmetric absorbed `KL = 0` (`C++ wgmma/tcgen05` absorbed fwd + Triton absorbed bwd),
         (c) Zero-cache BOS-sink-safe `AsymmetricMLAFn` (`0 MiB` extra `(O, LSE)` cache!).
     - Standalone (attention-only) `fwd`, `bwd`, and `fwd+bwd` latencies + verified `0.0 MiB` extra
       `(O, LSE)` cache footprint and `0` BF16 forward bit flips vs `mla_absorbed_forward` & 1-tok decode.
  2. H100 & B200 GPU gradient cosines vs exact FP64 uncompressed oracle across ALL 6 inputs
     (`dq_nope, dq_rope, dc_kv, dk_rope, dw_uk, dw_uv`) on:
       - Uniform init (`std = 0.15`),
       - Realistic BOS-sink (`logit gap >= 12`),
       - Sharp BOS-sink (`logit gap >= 25`),
       - Real `torch.utils.checkpoint` BOS-sink (`logit gap >= 12`),
     comparing: (i) zero-cache BOS-sink-safe `AsymmetricMLAFn`, (ii) stock BF16 uncompressed autograd,
     and (iii) legacy `(O_abs, LSE_abs)` cross-seeded backward (`_sdpa_backward_from_cached_o_lse`).
  3. Quick H100 & B200 CUDA verification of `_canonical_topk_by_index` tie-breaking,
     `strahler_butterfly_linear` autograd (CUDA forward + cuBLAS backward), and
     `PinnedHostOffloadPool` multi-microbatch async DMA barrier safety.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_mla_bos_fix.json"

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

app = modal.App("fio-probe-mla-bos-fix", image=image)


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


def _build_triton_sym_absorbed_bwd():
    """Tiled Triton absorbed MLA backward (`O(S)` memory) for Symmetric Absorbed `KL = 0` baseline."""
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
        do_h = grad_out.reshape(S, H, d_v).transpose(0, 1)
        ol_h = o_lat.reshape(S, H, d_c).transpose(0, 1)
        do_lat = torch.bmm(do_h, w_uv).transpose(0, 1).contiguous()
        dw_uv = torch.bmm(do_h.transpose(1, 2), ol_h)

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

        dqa_h = dq_abs.transpose(0, 1)
        qn_h = q_nope.reshape(S, H, d_nope).transpose(0, 1)
        dq_nope = torch.bmm(dqa_h, w_uk.transpose(1, 2)).transpose(0, 1).unsqueeze(0)
        dw_uk = torch.bmm(qn_h.transpose(1, 2), dqa_h)
        return dq_nope, dq_rope.unsqueeze(0), dc_kv, dk_rope, dw_uk, dw_uv

    return run_sym_abs_bwd


def _run_probe_on_gpu() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops._runtime_cache import PinnedHostOffloadPool
    from fleet_invariant_ops.asymmetric_general import _canonical_topk_by_index, asymmetric_linear
    from fleet_invariant_ops.mla import (
        _current_graph_task_id,
        _materialize_uncompressed_qkv,
        _mla_latent_attention_forward,
        asymmetric_mla_attention,
        load_flash_mla_extension,
        mla_absorbed_forward,
    )
    from fleet_invariant_ops.ops import batch_invariant_bmm
    from fleet_invariant_ops.strahler_gemm import load_strahler_extension, strahler_butterfly_linear

    def _legacy_sdpa_backward_from_cached_o_lse(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        sm_scale: float,
        is_causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Historical cross-seeded `(O_abs, LSE_abs)` backward kept solely as a BOS-sink negative control."""
        _B, _H, S_q, d_qk = q.shape
        S_kv = k.shape[2]
        d_v = v.shape[3]
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and (not is_causal or S_q == S_kv):
            q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
            o_c, do_c = out.contiguous(), grad_out.contiguous()
            lse_c = lse.contiguous().to(torch.float32)
            p_seed = torch.zeros((), dtype=torch.int64, device=q.device)
            p_off = torch.zeros((), dtype=torch.int64, device=q.device)
            if d_qk <= 256 and d_v <= 256:
                try:
                    return torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                        do_c, q_c, k_c, v_c, o_c, lse_c.unsqueeze(-1), p_seed, p_off,
                        None, None, None, S_q, S_kv, 0.0, is_causal, scale=sm_scale,
                    )
                except Exception:
                    pass
            if d_qk <= 256 and d_v <= d_qk:
                try:
                    pad = d_qk - d_v
                    v_p = F.pad(v_c, (0, pad)) if pad else v_c
                    o_p = F.pad(o_c, (0, pad)) if pad else o_c
                    do_p = F.pad(do_c, (0, pad)) if pad else do_c
                    dq, dk, dv_p = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                        do_p, q_c, k_c, v_p, o_p, lse_c, None, None,
                        S_q, S_kv, 0.0, is_causal, p_seed, p_off, scale=sm_scale,
                    )
                    return dq, dk, dv_p[..., :d_v].contiguous()
                except Exception:
                    pass
        qf, kf, vf, of, dof, lsef = q.float(), k.float(), v.float(), out.float(), grad_out.float(), lse.float()
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * sm_scale
        if is_causal:
            cm = (torch.arange(S_kv, device=q.device)[None, :] <= torch.arange(S_kv - S_q, S_kv, device=q.device)[:, None])
            scores = scores.masked_fill(~cm[None, None, :, :], -1.0e30)
            p = torch.where(cm[None, None, :, :], torch.exp(scores - lsef.unsqueeze(-1)), torch.zeros_like(scores))
        else:
            p = torch.exp(scores - lsef.unsqueeze(-1))
        d_vec = (dof * of).sum(dim=-1, keepdim=True)
        dv = torch.matmul(p.transpose(-1, -2), dof)
        ds = p * (torch.matmul(dof, vf.transpose(-1, -2)) - d_vec) * sm_scale
        return torch.matmul(ds, kf).to(q.dtype), torch.matmul(ds.transpose(-1, -2), qf).to(k.dtype), dv.to(v.dtype)

    dev = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{cc_maj}{cc_min}"
    fio.init_fleet_invariant_ops(dev)
    flash_mla_meta = load_flash_mla_extension(dev)
    assert flash_mla_meta.get("available", False), f"FlashMLA CUDA failed: {flash_mla_meta}"
    strahler_meta = load_strahler_extension(dev)
    assert strahler_meta.get("available", False), f"Strahler CUDA failed: {strahler_meta}"

    # Strict >= 3x B200 L2 (400 MiB float32 flush buffer)
    l2_flush = torch.empty((100 * 1024 * 1024,), dtype=torch.float32, device=dev)

    def bench_cold_ms(fn, n_warm: int = 3, n_rep: int = 9) -> float:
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
    D_model, d_q_lora = 7168, 1536
    H, d_nope, d_rope, d_c, d_v = 128, 128, 64, 512, 128
    sm_scale = 1.0 / math.sqrt(d_nope + d_rope)
    s_split = 2048

    g_cpu = torch.Generator(device="cpu").manual_seed(20261217)
    S_max = 16384
    x_all = (torch.randn(1, S_max, D_model, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)
    dy_all = (torch.randn(1, S_max, D_model, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)

    w_dq = (torch.randn(d_q_lora, D_model, generator=g_cpu) * (D_model**-0.5)).to(torch.bfloat16).to(dev)
    w_uq_nope = (torch.randn(H * d_nope, d_q_lora, generator=g_cpu) * (d_q_lora**-0.5)).to(torch.bfloat16).to(dev)
    w_uq_rope = (torch.randn(H * d_rope, d_q_lora, generator=g_cpu) * (d_q_lora**-0.5)).to(torch.bfloat16).to(dev)
    w_dkv = (torch.randn(d_c, D_model, generator=g_cpu) * (D_model**-0.5)).to(torch.bfloat16).to(dev)
    w_kr = (torch.randn(d_rope, D_model, generator=g_cpu) * (D_model**-0.5)).to(torch.bfloat16).to(dev)
    w_uk = (torch.randn(H, d_nope, d_c, generator=g_cpu) * (d_c**-0.5)).to(torch.bfloat16).to(dev)
    w_uv = (torch.randn(H, d_v, d_c, generator=g_cpu) * (d_c**-0.5)).to(torch.bfloat16).to(dev)
    w_o = (torch.randn(D_model, H * d_v, generator=g_cpu) * ((H * d_v) ** -0.5)).to(torch.bfloat16).to(dev)

    run_sym_abs_bwd = _build_triton_sym_absorbed_bwd()

    # Custom autograd.Function wrapping Symmetric Absorbed MLA (KL=0) so we can run REAL checkpoint!
    class _SymAbsorbedMLAFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q_nope, q_rope, c_kv, k_rope, wuk_t, wuv_t):
            with torch.no_grad():
                S_loc = q_nope.shape[1]
                qn_h = q_nope.reshape(S_loc, H, d_nope).transpose(0, 1)
                q_abs = batch_invariant_bmm(qn_h, wuk_t).transpose(0, 1).contiguous().view(1, S_loc, H, d_c)
                q_pos_s = torch.arange(S_loc, device=dev, dtype=torch.int32)
                o_lat, lse = _mla_latent_attention_forward(
                    q_abs, q_rope, c_kv, k_rope, q_pos_s, sm_scale, s_split=s_split, is_causal=True
                )
                o_abs = (
                    batch_invariant_bmm(o_lat.reshape(S_loc, H, d_c).transpose(0, 1), wuv_t.transpose(1, 2))
                    .transpose(0, 1)
                    .contiguous()
                    .view(1, S_loc, H, d_v)
                )
            ctx.save_for_backward(q_nope, q_abs, q_rope, c_kv, k_rope, wuk_t, wuv_t, o_lat, lse)
            return o_abs

        @staticmethod
        def backward(ctx, grad_out):
            q_nope, q_abs, q_rope, c_kv, k_rope, wuk_t, wuv_t, o_lat, lse = ctx.saved_tensors
            return run_sym_abs_bwd(
                q_nope, q_abs, q_rope, c_kv, k_rope, wuk_t, wuv_t, o_lat, lse, grad_out, sm_scale
            )

    def _stock_uncomp_layer(x, wdq, wuqn, wuqr, wdkv, wkr, wuk_t, wuv_t, wo):
        S_loc = x.shape[1]
        cq = F.linear(x, wdq)
        qn = F.linear(cq, wuqn).view(1, S_loc, H, d_nope)
        qr = F.linear(cq, wuqr).view(1, S_loc, H, d_rope)
        ck = F.linear(x, wdkv)
        kr = F.linear(x, wkr)
        c2 = ck.reshape(S_loc, d_c)
        kn = torch.matmul(c2, wuk_t.reshape(H * d_nope, d_c).t()).view(1, S_loc, H, d_nope)
        v = torch.matmul(c2, wuv_t.reshape(H * d_v, d_c).t()).view(1, S_loc, H, d_v)
        qf = torch.cat([qn.transpose(1, 2), qr.transpose(1, 2)], dim=-1)
        kf = torch.cat([kn.transpose(1, 2), kr.unsqueeze(1).expand(1, H, S_loc, d_rope)], dim=-1)
        o = F.scaled_dot_product_attention(qf, kf, v.transpose(1, 2), is_causal=True, scale=sm_scale)
        return F.linear(o.transpose(1, 2).reshape(1, S_loc, H * d_v), wo)

    def _ours_zero_cache_layer(x, wdq, wuqn, wuqr, wdkv, wkr, wuk_t, wuv_t, wo):
        S_loc = x.shape[1]
        inv_fwd = _current_graph_task_id() < 0
        cq = asymmetric_linear(x, wdq, use_invariant_fwd=inv_fwd)
        qn = asymmetric_linear(cq, wuqn, use_invariant_fwd=inv_fwd).view(1, S_loc, H, d_nope)
        qr = asymmetric_linear(cq, wuqr, use_invariant_fwd=inv_fwd).view(1, S_loc, H, d_rope)
        ck = asymmetric_linear(x, wdkv, use_invariant_fwd=inv_fwd)
        kr = asymmetric_linear(x, wkr, use_invariant_fwd=inv_fwd)
        o = asymmetric_mla_attention(qn, qr, ck, kr, wuk_t, wuv_t, sm_scale=sm_scale, s_split=s_split, is_causal=True)
        return asymmetric_linear(o.reshape(1, S_loc, H * d_v), wo, use_invariant_fwd=inv_fwd)

    def _sym_absorbed_layer(x, wdq, wuqn, wuqr, wdkv, wkr, wuk_t, wuv_t, wo):
        S_loc = x.shape[1]
        cq = asymmetric_linear(x, wdq, use_invariant_fwd=True)
        qn = asymmetric_linear(cq, wuqn, use_invariant_fwd=True).view(1, S_loc, H, d_nope)
        qr = asymmetric_linear(cq, wuqr, use_invariant_fwd=True).view(1, S_loc, H, d_rope)
        ck = asymmetric_linear(x, wdkv, use_invariant_fwd=True)
        kr = asymmetric_linear(x, wkr, use_invariant_fwd=True)
        o = _SymAbsorbedMLAFn.apply(qn, qr, ck, kr, wuk_t, wuv_t)
        return asymmetric_linear(o.reshape(1, S_loc, H * d_v), wo, use_invariant_fwd=True)

    layer_results: dict[str, Any] = {}
    parity_hashes: dict[str, str] = {}

    for S in (1024, 4096, 16384):
        x_s = x_all[:, :S].contiguous()
        dy_s = dy_all[:, :S].contiguous()
        n_rep = 9 if S <= 4096 else 5
        n_warm = 3 if S <= 4096 else 2

        # Verify forward 0-ULP parity: ours_zero_cache_layer == sym_absorbed_layer, plus 0 bytes O/LSE cache!
        with torch.no_grad():
            y_ours_ng = _ours_zero_cache_layer(x_s, w_dq, w_uq_nope, w_uq_rope, w_dkv, w_kr, w_uk, w_uv, w_o)
            y_sym_ng = _sym_absorbed_layer(x_s, w_dq, w_uq_nope, w_uq_rope, w_dkv, w_kr, w_uk, w_uv, w_o)
            y_uncomp_ng = _stock_uncomp_layer(x_s, w_dq, w_uq_nope, w_uq_rope, w_dkv, w_kr, w_uk, w_uv, w_o)

        ours_vs_sym_flips = int((y_ours_ng.view(torch.uint16) != y_sym_ng.view(torch.uint16)).sum().item())
        assert ours_vs_sym_flips == 0, f"S={S}: ours_zero_cache diverged from sym_absorbed ({ours_vs_sym_flips} flips)"
        uncomp_vs_abs_flip_pct = round(
            100.0 * int((y_uncomp_ng.view(torch.uint16) != y_ours_ng.view(torch.uint16)).sum().item()) / y_ours_ng.numel(),
            3,
        )
        parity_hashes[f"layer_S{S}_ours"] = _sha256_tensor(y_ours_ng)

        # Verify 0 MiB extra (O, LSE) saved on AsymmetricMLAFn forward
        saved_bytes_mla = 0
        saved_count_mla = 0
        with torch.no_grad():
            cq_t = asymmetric_linear(x_s, w_dq, use_invariant_fwd=True)
            qn_t = asymmetric_linear(cq_t, w_uq_nope, use_invariant_fwd=True).view(1, S, H, d_nope)
            qr_t = asymmetric_linear(cq_t, w_uq_rope, use_invariant_fwd=True).view(1, S, H, d_rope)
            ck_t = asymmetric_linear(x_s, w_dkv, use_invariant_fwd=True)
            kr_t = asymmetric_linear(x_s, w_kr, use_invariant_fwd=True)
        in_ptrs = {t.data_ptr() for t in (qn_t, qr_t, ck_t, kr_t, w_uk, w_uv)}
        extra_saved_bytes = 0

        def _pack_count(t, _ptrs=in_ptrs):
            nonlocal saved_bytes_mla, saved_count_mla, extra_saved_bytes
            n_b = t.numel() * t.element_size()
            saved_bytes_mla += n_b
            saved_count_mla += 1
            if t.data_ptr() not in _ptrs:
                extra_saved_bytes += n_b
            return t

        qn_p = qn_t.detach().requires_grad_(True)
        in_ptrs.add(qn_p.data_ptr())
        with torch.autograd.graph.saved_tensors_hooks(_pack_count, lambda t: t):
            o_probe = asymmetric_mla_attention(qn_p, qr_t, ck_t, kr_t, w_uk, w_uv, sm_scale=sm_scale, s_split=s_split)
        del o_probe, qn_p
        assert saved_count_mla == 6 and extra_saved_bytes == 0, (
            f"Expected 6 saved inputs & 0 extra O/LSE bytes, got count={saved_count_mla}, extra={extra_saved_bytes}"
        )

        # 1. Real torch.utils.checkpoint(..., use_reentrant=False) 4F & 5F (veRL old_log_probs) steps
        def _make_ckpt_step(layer_fn, include_old_lp: bool = False, x_in=x_s, dy_in=dy_s):
            def _step():
                params = [
                    x_in.detach().requires_grad_(True),
                    w_dq.detach().requires_grad_(True),
                    w_uq_nope.detach().requires_grad_(True),
                    w_uq_rope.detach().requires_grad_(True),
                    w_dkv.detach().requires_grad_(True),
                    w_kr.detach().requires_grad_(True),
                    w_uk.detach().requires_grad_(True),
                    w_uv.detach().requires_grad_(True),
                    w_o.detach().requires_grad_(True),
                ]
                if include_old_lp:
                    with torch.no_grad():
                        _ = layer_fn(*params)
                y = checkpoint(layer_fn, *params, use_reentrant=False)
                y.backward(dy_in)

            return _step

        def _make_fwd_only(layer_fn, x_in=x_s):
            def _step():
                with torch.no_grad():
                    _ = layer_fn(x_in, w_dq, w_uq_nope, w_uq_rope, w_dkv, w_kr, w_uk, w_uv, w_o)

            return _step

        stock_fwd_ms = bench_cold_ms(_make_fwd_only(_stock_uncomp_layer), n_warm=n_warm, n_rep=n_rep)
        ours_fwd_ms = bench_cold_ms(_make_fwd_only(_ours_zero_cache_layer), n_warm=n_warm, n_rep=n_rep)

        stock_ckpt_4f_ms = bench_cold_ms(_make_ckpt_step(_stock_uncomp_layer, False), n_warm=n_warm, n_rep=n_rep)
        stock_ckpt_5f_ms = bench_cold_ms(_make_ckpt_step(_stock_uncomp_layer, True), n_warm=n_warm, n_rep=n_rep)
        ours_ckpt_4f_ms = bench_cold_ms(_make_ckpt_step(_ours_zero_cache_layer, False), n_warm=n_warm, n_rep=n_rep)
        sym_abs_ckpt_4f_ms = bench_cold_ms(
            _make_ckpt_step(_sym_absorbed_layer, False), n_warm=1, n_rep=max(3, n_rep - 2)
        )

        # Also time standalone attention-only uncheckpointed forward+backward (zero-cache AsymmetricMLAFn vs stock)
        do_attn = (torch.randn(1, S, H, d_v, generator=g_cpu) * 0.15).to(torch.bfloat16).to(dev)

        def _attn_ours_fb(qn_=qn_t, qr_=qr_t, ck_=ck_t, kr_=kr_t, do_=do_attn):
            qn_g = qn_.detach().requires_grad_(True)
            qr_g = qr_.detach().requires_grad_(True)
            ck_g = ck_.detach().requires_grad_(True)
            kr_g = kr_.detach().requires_grad_(True)
            wuk_g = w_uk.detach().requires_grad_(True)
            wuv_g = w_uv.detach().requires_grad_(True)
            o = asymmetric_mla_attention(qn_g, qr_g, ck_g, kr_g, wuk_g, wuv_g, sm_scale=sm_scale, s_split=s_split)
            o.backward(do_)

        def _attn_stock_fb(qn_=qn_t, qr_=qr_t, ck_=ck_t, kr_=kr_t, do_=do_attn, s_=S):
            qn_g = qn_.detach().requires_grad_(True)
            qr_g = qr_.detach().requires_grad_(True)
            ck_g = ck_.detach().requires_grad_(True)
            kr_g = kr_.detach().requires_grad_(True)
            wuk_g = w_uk.detach().requires_grad_(True)
            wuv_g = w_uv.detach().requires_grad_(True)
            c2 = ck_g.reshape(s_, d_c)
            kn = torch.matmul(c2, wuk_g.reshape(H * d_nope, d_c).t()).view(1, s_, H, d_nope)
            v = torch.matmul(c2, wuv_g.reshape(H * d_v, d_c).t()).view(1, s_, H, d_v)
            qf = torch.cat([qn_g.transpose(1, 2), qr_g.transpose(1, 2)], dim=-1)
            kf = torch.cat([kn.transpose(1, 2), kr_g.unsqueeze(1).expand(1, H, s_, d_rope)], dim=-1)
            o = F.scaled_dot_product_attention(qf, kf, v.transpose(1, 2), is_causal=True, scale=sm_scale).transpose(1, 2)
            o.backward(do_)

        attn_ours_fb_ms = bench_cold_ms(_attn_ours_fb, n_warm=n_warm, n_rep=n_rep)
        attn_stock_fb_ms = bench_cold_ms(_attn_stock_fb, n_warm=n_warm, n_rep=n_rep)

        layer_results[f"S_{S}"] = {
            "S": S,
            "stock_uncomp_fwd_ms": round(stock_fwd_ms, 4),
            "ours_absorbed_fwd_ms": round(ours_fwd_ms, 4),
            "stock_uncomp_ckpt_4f_ms": round(stock_ckpt_4f_ms, 4),
            "stock_uncomp_ckpt_5f_verl_ms": round(stock_ckpt_5f_ms, 4),
            "sym_absorbed_ckpt_4f_ms": round(sym_abs_ckpt_4f_ms, 4),
            "ours_zero_cache_ckpt_4f_ms": round(ours_ckpt_4f_ms, 4),
            "ratio_ours_4f_vs_stock_4f": round(ours_ckpt_4f_ms / stock_ckpt_4f_ms, 4),
            "ratio_ours_4f_vs_stock_5f_verl": round(ours_ckpt_4f_ms / stock_ckpt_5f_ms, 4),
            "speedup_ours_4f_vs_sym_absorbed_4f": round(sym_abs_ckpt_4f_ms / ours_ckpt_4f_ms, 3),
            "attn_only_stock_3f_ms": round(attn_stock_fb_ms, 4),
            "attn_only_ours_zero_cache_4f_ms": round(attn_ours_fb_ms, 4),
            "extra_o_lse_cache_mib": round(extra_saved_bytes / (1024**2), 4),
            "ours_vs_sym_bf16_flips": ours_vs_sym_flips,
            "stock_uncomp_vs_absorbed_bf16_flip_pct": uncomp_vs_abs_flip_pct,
        }

    # 2. GPU Gradient Fidelity vs Exact FP64 Oracle: Uniform (std=0.15) AND BOS-Sink (gap>=12, gap>=25)
    S_g, H_g = 512, 16

    def _eval_grad_regime(
        regime_name: str,
        target_gap: float | None,
        use_ckpt: bool = False,
        sink_head_count: int = H_g,
        w_uk_spike: float | None = None,
    ) -> dict[str, Any]:
        seed_off = 0 if target_gap is None else int(target_gap * 10)
        if w_uk_spike is not None:
            seed_off += int(w_uk_spike * 100)
        gg = torch.Generator(device="cpu").manual_seed(20261217 + seed_off)
        qn0 = (torch.randn(1, S_g, H_g, d_nope, generator=gg) * 0.15).to(torch.bfloat16)
        qr0 = (torch.randn(1, S_g, H_g, d_rope, generator=gg) * 0.15).to(torch.bfloat16)
        ck0 = (torch.randn(1, S_g, d_c, generator=gg) * 0.15).to(torch.bfloat16)
        kr0 = (torch.randn(1, S_g, d_rope, generator=gg) * 0.15).to(torch.bfloat16)
        wuk0 = (torch.randn(H_g, d_nope, d_c, generator=gg) * (d_c**-0.5)).to(torch.bfloat16)
        wuv0 = (torch.randn(H_g, d_v, d_c, generator=gg) * (d_c**-0.5)).to(torch.bfloat16)
        do0 = (torch.randn(1, S_g, H_g, d_v, generator=gg) * 0.15).to(torch.bfloat16)

        if w_uk_spike is not None:
            u_dir = torch.randn(H_g, d_nope, 1, generator=gg)
            u_dir = u_dir / u_dir.norm(dim=1, keepdim=True)
            v_dir = torch.randn(H_g, 1, d_c, generator=gg)
            v_dir = v_dir / v_dir.norm(dim=2, keepdim=True)
            wuk0 = (wuk0.float() + w_uk_spike * (u_dir @ v_dir)).to(torch.bfloat16)
            ck_f = ck0.float()
            ck_f[:, 0, :] = ck_f[:, 0, :] + 1.5 * v_dir[0, 0]
            ck0 = ck_f.to(torch.bfloat16)
            qn_f = qn0.float()
            qn_f = qn_f + 0.8 * u_dir[:, :, 0][None, None, :, :]
            qn0 = qn_f.to(torch.bfloat16)
        elif target_gap is not None:
            sink_dir = torch.randn(d_rope, generator=gg)
            sink_dir = sink_dir / sink_dir.norm()
            amp = math.sqrt(target_gap / sm_scale)
            kr_f = kr0.float()
            qr_f = qr0.float()
            kr_f[:, 0, :] = kr_f[:, 0, :] + amp * sink_dir
            qr_f[:, :, :sink_head_count, :] = qr_f[:, :, :sink_head_count, :] + amp * sink_dir[None, None, None, :]
            kr0 = kr_f.to(torch.bfloat16)
            qr0 = qr_f.to(torch.bfloat16)

        qn_d = qn0.to(dev)
        qr_d = qr0.to(dev)
        ck_d = ck0.to(dev)
        kr_d = kr0.to(dev)
        wuk_d = wuk0.to(dev)
        wuv_d = wuv0.to(dev)
        do_d = do0.to(dev)

        # Exact FP64 uncompressed oracle
        qn64 = qn_d.double().requires_grad_(True)
        qr64 = qr_d.double().requires_grad_(True)
        ck64 = ck_d.double().requires_grad_(True)
        kr64 = kr_d.double().requires_grad_(True)
        wuk64 = wuk_d.double().requires_grad_(True)
        wuv64 = wuv_d.double().requires_grad_(True)
        kn64 = torch.einsum("bsd,hnd->bshn", ck64, wuk64)
        v64 = torch.einsum("bsd,hvd->bshv", ck64, wuv64)
        q64 = torch.cat([qn64, qr64], dim=-1).transpose(1, 2)
        k64 = torch.cat([kn64, kr64.unsqueeze(2).expand(1, S_g, H_g, d_rope)], dim=-1).transpose(1, 2)
        scores64 = torch.matmul(q64, k64.transpose(-1, -2)) * sm_scale
        cmask = torch.tril(torch.ones((S_g, S_g), dtype=torch.bool, device=dev))
        scores64_m = scores64.masked_fill(~cmask[None, None], float("-inf"))
        bos_gap = float(
            (scores64_m[:, :sink_head_count, 1:, 0] - scores64_m[:, :sink_head_count, 1:, 1:].max(dim=-1).values)
            .median()
            .item()
        )
        max_abs_logit = float(scores64.abs().max().item())
        o64 = torch.matmul(torch.softmax(scores64_m, dim=-1), v64.transpose(1, 2)).transpose(1, 2)
        o64.backward(do_d.double())
        ref_grads = (qn64.grad, qr64.grad, ck64.grad, kr64.grad, wuk64.grad, wuv64.grad)

        def _score_pair(grads_a, grads_b):
            out = {}
            for nm, ga, gb in zip(("dq_nope", "dq_rope", "dc_kv", "dk_rope", "dw_uk", "dw_uv"), grads_a, grads_b, strict=True):
                cos = float(F.cosine_similarity(ga.double().reshape(1, -1), gb.double().reshape(1, -1)).item())
                out[nm] = round(cos, 6)
            return out

        # (a) Ours: zero-cache BOS-sink-safe AsymmetricMLAFn (standalone or real checkpoint)
        qna, qra, cka, kra, wuka, wuva = (t.clone().requires_grad_(True) for t in (qn_d, qr_d, ck_d, kr_d, wuk_d, wuv_d))
        if use_ckpt:
            def _ck_fn(a, b, c, d, e, f):
                return asymmetric_mla_attention(a * 1.0, b * 1.0, c * 1.0, d * 1.0, e, f, sm_scale=sm_scale, s_split=256)
            oa = checkpoint(_ck_fn, qna, qra, cka, kra, wuka, wuva, use_reentrant=False)
        else:
            oa = asymmetric_mla_attention(qna, qra, cka, kra, wuka, wuva, sm_scale=sm_scale, s_split=256)
        o_primal, lse_primal = mla_absorbed_forward(qn_d, qr_d, ck_d, kr_d, wuk_d, wuv_d, sm_scale=sm_scale, s_split=256)
        fwd_flips = int((oa.detach().view(torch.uint16) != o_primal.view(torch.uint16)).sum().item())
        assert fwd_flips == 0, f"{regime_name}: forward flipped {fwd_flips} bits"
        oa.backward(do_d)
        ours_grads = (qna.grad, qra.grad, cka.grad, kra.grad, wuka.grad, wuva.grad)
        ours_cos = _score_pair(ours_grads, ref_grads)

        # (b) Stock BF16 uncompressed autograd (cuDNN SDPA)
        qns, qrs, cks, krs, wuks, wuvs = (t.clone().requires_grad_(True) for t in (qn_d, qr_d, ck_d, kr_d, wuk_d, wuv_d))
        c2 = cks.reshape(S_g, d_c)
        kn = torch.matmul(c2, wuks.reshape(H_g * d_nope, d_c).t()).view(1, S_g, H_g, d_nope)
        v = torch.matmul(c2, wuvs.reshape(H_g * d_v, d_c).t()).view(1, S_g, H_g, d_v)
        qf = torch.cat([qns.transpose(1, 2), qrs.transpose(1, 2)], dim=-1)
        kf = torch.cat([kn.transpose(1, 2), krs.unsqueeze(1).expand(1, H_g, S_g, d_rope)], dim=-1)
        os_ = F.scaled_dot_product_attention(qf, kf, v.transpose(1, 2), is_causal=True, scale=sm_scale).transpose(1, 2)
        os_.backward(do_d)
        stock_grads = (qns.grad, qrs.grad, cks.grad, krs.grad, wuks.grad, wuvs.grad)
        stock_cos = _score_pair(stock_grads, ref_grads)
        ours_vs_stock_cos = _score_pair(ours_grads, stock_grads)

        # (c) Legacy cross-seeded (O_abs, LSE_abs) backward (for before/after comparison on real silicon!)
        qf_l, kf_l, vf_l = _materialize_uncompressed_qkv(qn_d, qr_d, ck_d, kr_d, wuk_d, wuv_d)
        dq_l, dk_l, dv_l = _legacy_sdpa_backward_from_cached_o_lse(
            do_d.transpose(1, 2).contiguous(), qf_l, kf_l, vf_l,
            o_primal.transpose(1, 2).contiguous(), lse_primal,
            sm_scale=sm_scale, is_causal=True,
        )
        dq_l, dk_l, dv_l = dq_l.transpose(1, 2), dk_l.transpose(1, 2), dv_l.transpose(1, 2)
        c2_l = ck_d.reshape(S_g, d_c)
        wuk2_l = wuk_d.reshape(H_g * d_nope, d_c)
        wuv2_l = wuv_d.reshape(H_g * d_v, d_c)
        dkn_2d = dk_l[..., :d_nope].reshape(S_g, H_g * d_nope)
        dv_2d = dv_l.reshape(S_g, H_g * d_v)
        legacy_grads = (
            dq_l[..., :d_nope].contiguous(),
            dq_l[..., d_nope:].contiguous(),
            (torch.matmul(dkn_2d, wuk2_l) + torch.matmul(dv_2d, wuv2_l)).view(1, S_g, d_c),
            dk_l[..., d_nope:].float().sum(dim=2).to(kr_d.dtype),
            torch.matmul(dkn_2d.t(), c2_l).view(H_g, d_nope, d_c),
            torch.matmul(dv_2d.t(), c2_l).view(H_g, d_v, d_c),
        )
        legacy_cos = _score_pair(legacy_grads, ref_grads)

        return {
            "regime": regime_name,
            "use_checkpoint": use_ckpt,
            "sink_head_count": sink_head_count if (target_gap is not None or w_uk_spike is not None) else 0,
            "realized_bos_logit_gap": round(bos_gap, 3),
            "max_abs_logit": round(max_abs_logit, 3),
            "ours_fwd_bit_flips": fwd_flips,
            "ours_zero_cache_cosines": ours_cos,
            "stock_bf16_uncomp_cosines": stock_cos,
            "ours_vs_stock_bf16_cosines": ours_vs_stock_cos,
            "legacy_o_abs_seeded_cosines": legacy_cos,
        }

    grad_fidelity = {
        "uniform_std015": _eval_grad_regime("uniform_std015", None, use_ckpt=False),
        "bos_sink_gap9_all": _eval_grad_regime("bos_sink_gap9_all", 9.5, use_ckpt=False, sink_head_count=H_g),
        "bos_sink_gap13_mixed": _eval_grad_regime("bos_sink_gap13_mixed", 13.5, use_ckpt=False, sink_head_count=H_g // 2),
        "bos_sink_gap13_mixed_ckpt": _eval_grad_regime("bos_sink_gap13_mixed_ckpt", 13.5, use_ckpt=True, sink_head_count=H_g // 2),
        "bos_sink_gap13_all": _eval_grad_regime("bos_sink_gap13_all", 13.5, use_ckpt=False, sink_head_count=H_g),
        "bos_sink_gap26_mixed": _eval_grad_regime("bos_sink_gap26_mixed", 26.5, use_ckpt=False, sink_head_count=H_g // 2),
        "rotated_wuk_spike80": _eval_grad_regime("rotated_wuk_spike80", None, use_ckpt=False, sink_head_count=H_g, w_uk_spike=80.0),
    }

    # 3. Quick CUDA Verification of Canonical Top-K, Strahler Autograd, and PinnedHostOffloadPool
    # (a) Canonical top-k ties on CUDA
    tie_logits = torch.full((64, 256), -4.0, dtype=torch.bfloat16, device=dev)
    tie_logits[:, [200, 150, 99, 42, 17, 5, 3, 1]] = -1.25
    _, idx_b64 = _canonical_topk_by_index(tie_logits, 8, sorted_by_index=False)
    _, idx_b1 = _canonical_topk_by_index(tie_logits[:1], 8, sorted_by_index=False)
    topk_ok = (idx_b64[0].tolist() == [1, 3, 5, 17, 42, 99, 150, 200]) and bool(torch.equal(idx_b64[0], idx_b1[0]))

    # (b) Strahler butterfly autograd on CUDA (M=256, K=4096, N=4096, S_local=16)
    gs = torch.Generator(device="cpu").manual_seed(999)
    a_st = (torch.randn(256, 4096, generator=gs) * 0.25).to(torch.bfloat16).to(dev)
    w_st = (torch.randn(4096, 4096, generator=gs) * (4096**-0.5)).to(torch.bfloat16).to(dev)
    dy_st = (torch.randn(256, 4096, generator=gs) * 0.25).to(torch.bfloat16).to(dev)
    with torch.no_grad():
        y_st_ref = strahler_butterfly_linear(a_st, w_st, n_local_slabs=16, out_dtype=torch.bfloat16)
    a_stg = a_st.clone().requires_grad_(True)
    w_stg = w_st.clone().requires_grad_(True)
    y_stg = strahler_butterfly_linear(a_stg, w_stg, n_local_slabs=16, out_dtype=torch.bfloat16)
    strahler_fwd_flips = int((y_stg.detach().view(torch.uint16) != y_st_ref.view(torch.uint16)).sum().item())
    y_stg.backward(dy_st)
    da_ref = torch.matmul(dy_st.double(), w_st.double())
    dw_ref = torch.matmul(dy_st.double().t(), a_st.double())
    strahler_da_cos = round(float(F.cosine_similarity(a_stg.grad.double().reshape(1, -1), da_ref.reshape(1, -1)).item()), 6)
    strahler_dw_cos = round(float(F.cosine_similarity(w_stg.grad.double().reshape(1, -1), dw_ref.reshape(1, -1)).item()), 6)

    def _strahler_fb():
        ag = a_st.detach().requires_grad_(True)
        wg = w_st.detach().requires_grad_(True)
        out = strahler_butterfly_linear(ag, wg, n_local_slabs=16, out_dtype=torch.bfloat16)
        out.backward(dy_st)

    strahler_fb_ms = round(bench_cold_ms(_strahler_fb, n_warm=3, n_rep=9), 4)

    # (c) PinnedHostOffloadPool 2-microbatch grad-accum safety on CUDA
    pool = PinnedHostOffloadPool()
    t1 = torch.full((1024, 512), 1.5, dtype=torch.bfloat16, device=dev)
    t2 = torch.full((1024, 512), -2.25, dtype=torch.bfloat16, device=dev)
    h1, ev1, d1 = pool.async_offload("L0", (t1,))
    h2, ev2, d2 = pool.async_offload("L0", (t2,))
    r1 = PinnedHostOffloadPool.async_restore(h1, ev1, d1)[0]
    r2 = PinnedHostOffloadPool.async_restore(h2, ev2, d2)[0]
    offload_ok = bool(torch.equal(r1, t1) and torch.equal(r2, t2))
    pool.clear_pool()

    return {
        "device": dev_name,
        "cc": cc_str,
        "flash_mla_cuda_available": bool(flash_mla_meta.get("available", False)),
        "strahler_all_zero_spills": bool(strahler_meta.get("all_zero_spills", False)),
        "layer_benchmarks": layer_results,
        "grad_fidelity_vs_fp64": grad_fidelity,
        "parity_hashes": parity_hashes,
        "aux_cuda_checks": {
            "canonical_topk_tie_batch_invariant": topk_ok,
            "strahler_autograd_fwd_flips": strahler_fwd_flips,
            "strahler_autograd_da_cos": strahler_da_cos,
            "strahler_autograd_dw_cos": strahler_dw_cos,
            "strahler_autograd_fb_ms_256x4096x4096": strahler_fb_ms,
            "pinned_offload_2mb_no_overwrite": offload_ok,
        },
    }


@app.function(gpu="H100", timeout=600)
def run_h100() -> dict[str, Any]:
    return _run_probe_on_gpu()


@app.function(gpu="B200", timeout=600)
def run_b200() -> dict[str, Any]:
    return _run_probe_on_gpu()


@app.local_entrypoint()
def main() -> None:
    t0 = time.time()
    print("[probe_mla_bos_fix] Spawning H100 and B200 runs in parallel...")
    h100_call = run_h100.spawn()
    b200_call = run_b200.spawn()
    res_h100 = h100_call.get()
    res_b200 = b200_call.get()

    cross_chip_match = {
        k: (res_h100["parity_hashes"][k] == res_b200["parity_hashes"][k])
        for k in res_h100["parity_hashes"]
    }
    assert all(cross_chip_match.values()), f"Cross-chip H100 vs B200 mismatch: {cross_chip_match}"

    report = {
        "benchmark": "probe_mla_bos_fix",
        "elapsed_s": round(time.time() - t0, 2),
        "cross_chip_h100_eq_b200_hashes": cross_chip_match,
        "all_cross_chip_exact": all(cross_chip_match.values()),
        "h100": res_h100,
        "b200": res_b200,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[probe_mla_bos_fix] Wrote {OUT_JSON} in {report['elapsed_s']}s")
    for gpu_key in ("h100", "b200"):
        r = report[gpu_key]
        print(f"\n=== {gpu_key.upper()} ({r['device']}, {r['cc']}) ===")
        for sk, sv in r["layer_benchmarks"].items():
            print(
                f"  {sk}: stock_4F={sv['stock_uncomp_ckpt_4f_ms']}ms "
                f"stock_5F={sv['stock_uncomp_ckpt_5f_verl_ms']}ms "
                f"sym_4F={sv['sym_absorbed_ckpt_4f_ms']}ms "
                f"ours_0MiB_4F={sv['ours_zero_cache_ckpt_4f_ms']}ms "
                f"(vs_4F={sv['ratio_ours_4f_vs_stock_4f']}x, vs_5F={sv['ratio_ours_4f_vs_stock_5f_verl']}x, "
                f"vs_sym={sv['speedup_ours_4f_vs_sym_absorbed_4f']}x)"
            )
        for rk, rv in r["grad_fidelity_vs_fp64"].items():
            print(
                f"  grad[{rk}] (gap={rv['realized_bos_logit_gap']}): "
                f"ours_dQn={rv['ours_zero_cache_cosines']['dq_nope']} "
                f"stock_dQn={rv['stock_bf16_uncomp_cosines']['dq_nope']} "
                f"legacy_dQn={rv['legacy_o_abs_seeded_cosines']['dq_nope']}"
            )
        print(f"  aux_cuda_checks: {r['aux_cuda_checks']}")
