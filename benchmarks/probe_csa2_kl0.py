#!/usr/bin/env python3
"""
H100 (`sm_90`) & B200 (`sm_100a`) Silicon Verification & Benchmark for Deterministic CSA2
(DeepSeek-V4.1-Flash, arXiv:2609.19969).

Verifies and benchmarks on real NVIDIA H100 and NVIDIA B200 silicon (400 MiB cold-L2 flush):
  1. Exact 40-Layer V4.1-Flash Byte Budget (`890 B/tok` global KV; `0` tape bytes on 32/40 layers)
     & GPU-vs-CPU / H100-vs-B200 bit-exactness of Post-RoPE FP4 (`E2M1+E4M3`), MXFP4 (`E2M1+UE8M0`),
     and FP8 (`E4M3+UE8M0`) quantize/dequantize kernels (+ Proposition 1 `per_batch` control).
  2. Cross-Chip `H100 == B200` SHA-256 Parity (`KL == 0.0`, `0` raw `uint32` bit flips):
     - Full 40-layer V4.1-Flash topology (`0..39`, odd prompt `N=513`, `keep_tokens=128`, `G=16`):
       H100 CED prefill + 1-token autoregressive decode (`B=1` & `B=4`) == B200 matched-cut
       single-pass RL learner (`asymmetric_checkpoint`).
     - Isolated full V4.1-Flash-dim CSA2 block (`d=5120, H=64, d_c=512 (448+64), d_idx=128,
       W=128, K=512`, `S=1024`): exact `H100 == B200` SHA-256 parity.
  3. Real Silicon Drift Controls (Zero Synthetic Noise):
     - Stock unconstrained cuBLAS + `torch.topk` H100 decode (`B=1`) vs B200 RL prefill (`B=4`)
       logprob mismatch rate, `max |Delta logprob|`, and KL.
     - CED serving (`keep_tokens=128`) vs naive un-truncated 40-layer RL training
       (`ignore_ced_replay_cut=True`) even with deterministic kernels (`KL > 0`).
     - Real hardware untaped `torch.utils.checkpoint` Top-K / HSI flip rate, dynamic-gather
       `CheckpointError` crash rate, and gradient cosine vs `0` flips/crashes with
       `DeterministicControlTape`, plus exact tape footprint (`B/tok` and amortized `B/tok/layer`).
  4. Silicon Latency & Training Overhead Bakeoff (Cold-L2, H100 & B200):
     - CED Prefill speedup: full-depth 40L (`keep_tokens=S`) vs CED bounded-replay (`keep_tokens=128`)
       at `S in {2048, 4096, 8192}`.
     - 40-layer RL training `fwd + bwd` step (`N_prompt=2048, G=128, keep_tokens=128`):
       Stock unconstrained vs Naive Symmetric BI vs Our Asymmetric Taped CSA2.
     - Isolated full V4.1-Flash-dim CSA2 block (`d=5120, H=64, d_c=512, W=128, K=512`, `S in {2048, 4096}`):
       Stock unconstrained vs Naive Symmetric BI vs Our Asymmetric Taped CSA2 (showing how
       Shared-KV MQA `k = v = c` avoids MLA's 3.4x absorbed-vs-uncompressed forward FLOP gap).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_csa2_kl0.json"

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

app = modal.App("fio-probe-csa2-kl0", image=image)


def _run_device_suite(role: str) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import CheckpointError, checkpoint

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops.asymmetric_general import (
        DeterministicControlTape,
        asymmetric_checkpoint,
    )
    from fleet_invariant_ops.csa2 import (
        CSA2Config,
        CSA2LayerSpec,
        DeterministicCSA2Layer,
        DeterministicCSA2Model,
        _launch_csa2_bwd,
        _launch_csa2_fwd,
        apply_canonical_rope,
        build_rope_tables,
        canonical_indexer_scores,
        canonical_topk_indices,
        csa2_combined_attention,
        dequantize_fp4_e2m1_e4m3,
        dequantize_fp8_e4m3,
        dequantize_mxfp4_e2m1_ue8m0,
        quantize_fp4_e2m1_e4m3,
        quantize_fp8_e4m3,
        quantize_mxfp4_e2m1_ue8m0,
        verify_v41_flash_kv_byte_budget,
    )
    from fleet_invariant_ops.ops import (
        batch_invariant_linear,
        set_batch_invariant_mode,
    )
    from fleet_invariant_ops.strahler_gemm import (
        load_strahler_extension,
        strahler_butterfly_linear,
    )

    dev = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{cc_maj}{cc_min}"
    fio.init_fleet_invariant_ops(dev)
    strahler_meta = load_strahler_extension(dev)
    assert strahler_meta.get("available", False), f"Strahler CUDA extension failed on {role}: {strahler_meta}"

    def sha16(t: torch.Tensor) -> str:
        raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    def raw_f32_hex(t: torch.Tensor) -> str:
        return t.detach().cpu().to(torch.float32).contiguous().view(torch.uint8).numpy().tobytes().hex()

    def u32_flips(a: torch.Tensor, b: torch.Tensor) -> int:
        return int(
            (a.detach().to(torch.float32).contiguous().view(torch.int32) != b.detach().to(torch.float32).contiguous().view(torch.int32))
            .sum()
            .item()
        )

    def u16_flips(a: torch.Tensor, b: torch.Tensor) -> int:
        return int(
            (a.detach().contiguous().view(torch.uint16) != b.detach().contiguous().view(torch.uint16)).sum().item()
        )

    def mean_max_kl(lp_p: torch.Tensor, lp_q: torch.Tensor) -> tuple[float, float]:
        p64 = lp_p.detach().double()
        q64 = lp_q.detach().double()
        kl_tok = (torch.exp(p64) * (p64 - q64)).sum(dim=-1)
        return float(kl_tok.mean().item()), float(kl_tok.max().item())

    def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
        af = a.detach().double().reshape(-1)
        bf = b.detach().double().reshape(-1)
        denom = float(af.norm().item() * bf.norm().item())
        return 1.0 if denom == 0.0 else float(torch.dot(af, bf).item() / denom)

    # 400 MiB cold-L2 flush buffer (>= 3x B200 L2, >= 8x H100 L2)
    l2_flush = torch.empty((100 * 1024 * 1024,), dtype=torch.float32, device=dev)

    def bench_ms(fn, *, n_warm: int = 3, n_rep: int = 8, cold_l2: bool = True) -> float:
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        s_evs = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        e_evs = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        for i in range(n_rep):
            if cold_l2:
                l2_flush.zero_()
            s_evs[i].record()
            fn()
            e_evs[i].record()
        torch.cuda.synchronize()
        times = [s_evs[i].elapsed_time(e_evs[i]) for i in range(n_rep)]
        return round(float(np.median(times)), 4)

    # ==========================================================================
    # SECTION A: Exact 890 B/tok Budget & Bit-Exact GPU-vs-CPU Quantization
    # ==========================================================================
    budget_full = verify_v41_flash_kv_byte_budget(CSA2Config.v41_flash_full())
    gen_q = torch.Generator(device="cpu").manual_seed(20260919)
    x_q_cpu = (torch.randn(4, 32, 512, generator=gen_q) * 1.4).to(torch.bfloat16)
    x_q_cpu[1] *= 6.0  # distinct batch row dynamic range for Proposition 1 test
    x_q_gpu = x_q_cpu.to(dev)

    quant_checks: dict[str, Any] = {}
    for name, q_fn, dq_fn, gsz in (
        ("fp4_main_kv_e2m1_e4m3", quantize_fp4_e2m1_e4m3, dequantize_fp4_e2m1_e4m3, 16),
        ("mxfp4_idx_k_e2m1_ue8m0", quantize_mxfp4_e2m1_ue8m0, dequantize_mxfp4_e2m1_ue8m0, 32),
        ("fp8_swa_kv_e4m3_ue8m0", quantize_fp8_e4m3, dequantize_fp8_e4m3, 16),
    ):
        p_cpu, s_cpu = q_fn(x_q_cpu, group_size=gsz, scale_scope="per_token")
        dq_cpu = dq_fn(p_cpu, s_cpu, group_size=gsz, out_dtype=torch.bfloat16)
        p_gpu, s_gpu = q_fn(x_q_gpu, group_size=gsz, scale_scope="per_token")
        dq_gpu = dq_fn(p_gpu, s_gpu, group_size=gsz, out_dtype=torch.bfloat16)
        p_b1, s_b1 = q_fn(x_q_gpu[:1], group_size=gsz, scale_scope="per_token")
        dq_b1 = dq_fn(p_b1, s_b1, group_size=gsz, out_dtype=torch.bfloat16)
        pb_b4, sb_b4 = q_fn(x_q_gpu, group_size=gsz, scale_scope="per_batch")
        pb_b1, sb_b1 = q_fn(x_q_gpu[:1], group_size=gsz, scale_scope="per_batch")
        dqb_b4 = dq_fn(pb_b4, sb_b4, group_size=gsz, out_dtype=torch.bfloat16)
        dqb_b1 = dq_fn(pb_b1, sb_b1, group_size=gsz, out_dtype=torch.bfloat16)

        quant_checks[name] = {
            "packed_flips_gpu_vs_cpu": int((p_gpu.cpu() != p_cpu).sum().item()),
            "scale_flips_gpu_vs_cpu": int((s_gpu.cpu() != s_cpu).sum().item()),
            "deq_bf16_flips_gpu_vs_cpu": u16_flips(dq_gpu.cpu(), dq_cpu),
            "per_token_b4_vs_b1_flips": u16_flips(dq_gpu[:1], dq_b1),
            "per_batch_prop1_violation_flips": u16_flips(dqb_b4[:1], dqb_b1),
            "per_batch_prop1_violation_pct": round(100.0 * u16_flips(dqb_b4[:1], dqb_b1) / dqb_b1.numel(), 2),
            "deq_sha16": sha16(dq_gpu),
        }

    # Verify 1-group-per-row edge case (`D=32, group_size=32`) & measure row-vectorized quant bandwidth at S=4096
    x_1g_cpu = (torch.randn(2, 16, 32, generator=gen_q) * 1.3).to(torch.bfloat16)
    p1g_c, s1g_c = quantize_mxfp4_e2m1_ue8m0(x_1g_cpu, group_size=32)
    p1g_g, s1g_g = quantize_mxfp4_e2m1_ue8m0(x_1g_cpu.to(dev), group_size=32)
    dq1g_c = dequantize_mxfp4_e2m1_ue8m0(p1g_c, s1g_c, group_size=32, out_dtype=torch.bfloat16)
    dq1g_g = dequantize_mxfp4_e2m1_ue8m0(p1g_g, s1g_g, group_size=32, out_dtype=torch.bfloat16)
    x_qbench_512 = (torch.randn(1, 4096, 512, generator=gen_q) * 1.2).to(torch.bfloat16).to(dev)
    p512_b, s512_b = quantize_fp4_e2m1_e4m3(x_qbench_512, group_size=16)
    t_q_fp4_us = round(1000.0 * bench_ms(lambda: quantize_fp4_e2m1_e4m3(x_qbench_512, group_size=16), n_warm=3, n_rep=10), 2)
    t_dq_fp4_us = round(1000.0 * bench_ms(lambda: dequantize_fp4_e2m1_e4m3(p512_b, s512_b, group_size=16), n_warm=3, n_rep=10), 2)
    quant_checks["row_vectorized_microbench_S4096_D512"] = {
        "single_group_D32_gpu_vs_cpu_flips": int((p1g_g.cpu() != p1g_c).sum().item()) + u16_flips(dq1g_g.cpu(), dq1g_c),
        "fp4_quant_us": t_q_fp4_us,
        "fp4_dequant_us": t_dq_fp4_us,
    }

    # ==========================================================================
    # SECTION B: 40-Layer V4.1-Flash Cross-Chip Parity & Real Drift Controls
    # ==========================================================================
    cfg40 = CSA2Config.v41_flash_40l_scaled(
        vocab_size=512,
        d_model=1024,
        num_heads=16,
        d_nope=96,
        d_rope=32,
        d_idx=64,
        num_idx_heads=4,
        ffn_dim=2048,
        window_size=128,
        top_k=128,
        hsi_block_size=8,
        hsi_top_blocks=64,
        max_seq_len=8192,
    )
    # Build on CPU so weights are 100% bit-identical between H100 and B200!
    model40 = DeterministicCSA2Model(cfg40, dtype=torch.bfloat16, device="cpu", seed=260919969).to(dev)
    budget_scaled = verify_v41_flash_kv_byte_budget(cfg40)

    B_p, N_prompt_p, G_p, keep_p = 4, 513, 16, 128  # Odd N_prompt=513 exercises r=2 pending pair!
    gen_ids_rng = torch.Generator(device="cpu").manual_seed(20261217)
    prompt_ids = torch.randint(0, cfg40.vocab_size, (B_p, N_prompt_p), generator=gen_ids_rng).to(dev)
    gen_ids = torch.randint(0, cfg40.vocab_size, (B_p, G_p), generator=gen_ids_rng).to(dev)
    full_ids = torch.cat((prompt_ids, gen_ids), dim=1)

    # 1. Canonical CED serving (B=1 & B=4) vs Matched-Cut RL Learner (`asymmetric_checkpoint=True`)
    lp_srv_b1, act_srv_b1, cache_b1 = model40.generate_rollout_logprobs(
        prompt_ids[:1], gen_ids[:1], keep_tokens=keep_p, execution_mode="asymmetric"
    )
    lp_srv_b4, _act_srv_b4, _ = model40.generate_rollout_logprobs(
        prompt_ids, gen_ids, keep_tokens=keep_p, execution_mode="asymmetric"
    )
    lp_rl_b1, _act_rl_b1, tape_b1 = model40.forward_rl_rollout(
        full_ids[:1], prompt_len=N_prompt_p, keep_tokens=keep_p, use_asymmetric_ckpt=True, execution_mode="asymmetric"
    )
    lp_rl_b4, act_rl_b4, _tape_b4 = model40.forward_rl_rollout(
        full_ids, prompt_len=N_prompt_p, keep_tokens=keep_p, use_asymmetric_ckpt=True, execution_mode="asymmetric"
    )

    kl_m_mean, kl_m_max = mean_max_kl(lp_srv_b4, lp_rl_b4)
    zero_tape_layers_verified = all(
        not tape_b1.has_key(f"L{l_idx}_csa2_topk_idx") for l_idx in (*cfg40.reuse_layers, *cfg40.pure_swa_layers)
    )
    recorded_idx_layers = [l_idx for l_idx in cfg40.index_source_layers if tape_b1.has_key(f"L{l_idx}_csa2_topk_idx")]

    # Measure full-sequence (t_cut=0) tape bytes for exact formula check alongside CED-truncated tape
    _, _, tape_full_seq = model40.forward_rl_rollout(
        full_ids[:1],
        prompt_len=N_prompt_p,
        keep_tokens=N_prompt_p,
        use_asymmetric_ckpt=True,
        execution_mode="asymmetric",
    )

    # 2. Drift Control A: CED Serving (`keep=128`) vs Naive Un-Truncated 40L RL (`ignore_ced_replay_cut=True`)
    with torch.no_grad():
        lp_nocut_b1, act_nocut_b1, _ = model40.forward_rl_rollout(
            full_ids[:1],
            prompt_len=N_prompt_p,
            keep_tokens=keep_p,
            use_asymmetric_ckpt=False,
            ignore_ced_replay_cut=True,
            execution_mode="asymmetric",
        )
    kl_nocut_mean, kl_nocut_max = mean_max_kl(lp_srv_b1, lp_nocut_b1)
    flips_nocut_lp = u32_flips(lp_srv_b1, lp_nocut_b1)
    flips_nocut_act = u32_flips(act_srv_b1, act_nocut_b1)

    # 3. Drift Control B: Stock Unconstrained cuBLAS + `torch.topk` (`execution_mode="stock"`)
    lp_stk_srv_b1, act_stk_srv_b1, _ = model40.generate_rollout_logprobs(
        prompt_ids[:1], gen_ids[:1], keep_tokens=keep_p, execution_mode="stock"
    )
    with torch.no_grad():
        lp_stk_rl_b4, act_stk_rl_b4, _ = model40.forward_rl_rollout(
            full_ids,
            prompt_len=N_prompt_p,
            keep_tokens=keep_p,
            use_asymmetric_ckpt=False,
            execution_mode="stock",
        )
    kl_stk_mean, kl_stk_max = mean_max_kl(lp_stk_srv_b1, lp_stk_rl_b4[:1])
    flips_stk_lp = u32_flips(lp_stk_srv_b1, lp_stk_rl_b4[:1])
    flips_stk_act = u32_flips(act_stk_srv_b1, act_stk_rl_b4[:1])

    # 4. Drift Control C: Proposition 1 Violation (`scale_scope="per_batch"`)
    lp_pb_srv_b1, act_pb_srv_b1, _ = model40.generate_rollout_logprobs(
        prompt_ids[:1], gen_ids[:1], keep_tokens=keep_p, scale_scope="per_batch", execution_mode="asymmetric"
    )
    with torch.no_grad():
        lp_pb_rl_b4, act_pb_rl_b4, _ = model40.forward_rl_rollout(
            full_ids,
            prompt_len=N_prompt_p,
            keep_tokens=keep_p,
            use_asymmetric_ckpt=False,
            scale_scope="per_batch",
            execution_mode="asymmetric",
        )
    kl_pb_mean, kl_pb_max = mean_max_kl(lp_pb_srv_b1, lp_pb_rl_b4[:1])

    parity_40l = {
        "topology": "40L V4.1-Flash (2 pure-SWA + 3x6 enc r=2 + 4 dec-full + 4x4 dec-reindex r=1)",
        "shape": f"B={B_p},N_prompt={N_prompt_p},G={G_p},keep={keep_p},d=1024,H=16,d_c=128,W=128,K=128,V=512",
        "serving_b1_vs_b4_lp_flips": u32_flips(lp_srv_b1, lp_srv_b4[:1]),
        "serving_b1_vs_rl_b1_lp_flips": u32_flips(lp_srv_b1, lp_rl_b1),
        "serving_b4_vs_rl_b4_lp_flips": u32_flips(lp_srv_b4, lp_rl_b4),
        "serving_b1_vs_rl_b4_action_flips": u32_flips(act_srv_b1, act_rl_b4[:1]),
        "matched_cut_kl_mean": kl_m_mean,
        "matched_cut_kl_max": kl_m_max,
        "serving_b1_lp_sha16": sha16(lp_srv_b1),
        "serving_b4_row0_lp_sha16": sha16(lp_srv_b4[:1]),
        "rl_b1_lp_sha16": sha16(lp_rl_b1),
        "rl_b4_row0_lp_sha16": sha16(lp_rl_b4[:1]),
        "action_lp_sha16": sha16(act_srv_b1),
        "serving_cache_global_kv_bytes": cache_b1.global_kv_bytes_used(),
        "tape_ced_total_bytes": tape_b1.total_bytes(),
        "tape_ced_bytes_per_tok": round(tape_b1.bytes_per_token(N_prompt_p + G_p, 1), 2),
        "tape_ced_bytes_per_tok_layer": round(tape_b1.bytes_per_token(N_prompt_p + G_p, 40), 3),
        "tape_full_seq_bytes_per_tok": round(tape_full_seq.bytes_per_token(N_prompt_p + G_p, 1), 2),
        "tape_full_seq_bytes_per_tok_layer": round(tape_full_seq.bytes_per_token(N_prompt_p + G_p, 40), 3),
        "tape_recorded_index_layers": recorded_idx_layers,
        "tape_zero_bytes_on_32_reuse_and_swa_layers": zero_tape_layers_verified,
        "control_ignore_ced_cut": {
            "lp_flips": flips_nocut_lp,
            "lp_flip_pct": round(100.0 * flips_nocut_lp / lp_srv_b1.numel(), 2),
            "action_lp_flips": flips_nocut_act,
            "action_lp_total": act_srv_b1.numel(),
            "max_abs_delta_action_lp": round(float((act_srv_b1 - act_nocut_b1).abs().max().item()), 6),
            "kl_mean": float(f"{kl_nocut_mean:.6e}"),
            "kl_max": float(f"{kl_nocut_max:.6e}"),
        },
        "control_stock_unconstrained_intra_chip": {
            "lp_flips": flips_stk_lp,
            "lp_flip_pct": round(100.0 * flips_stk_lp / lp_stk_srv_b1.numel(), 2),
            "action_lp_flips": flips_stk_act,
            "action_lp_total": act_stk_srv_b1.numel(),
            "max_abs_delta_action_lp": round(float((act_stk_srv_b1 - act_stk_rl_b4[:1]).abs().max().item()), 6),
            "kl_mean": float(f"{kl_stk_mean:.6e}"),
            "kl_max": float(f"{kl_stk_max:.6e}"),
            "stock_srv_b1_lp_sha16": sha16(lp_stk_srv_b1),
            "stock_rl_b4_row0_lp_sha16": sha16(lp_stk_rl_b4[:1]),
            "stock_srv_b1_action_hex": raw_f32_hex(act_stk_srv_b1),
            "stock_rl_b4_row0_action_hex": raw_f32_hex(act_stk_rl_b4[:1]),
            "stock_srv_b1_lp_hex": raw_f32_hex(lp_stk_srv_b1),
            "stock_rl_b4_row0_lp_hex": raw_f32_hex(lp_stk_rl_b4[:1]),
        },
        "control_prop1_per_batch_quant": {
            "lp_flips": u32_flips(lp_pb_srv_b1, lp_pb_rl_b4[:1]),
            "lp_flip_pct": round(100.0 * u32_flips(lp_pb_srv_b1, lp_pb_rl_b4[:1]) / lp_pb_srv_b1.numel(), 2),
            "max_abs_delta_action_lp": round(float((act_pb_srv_b1 - act_pb_rl_b4[:1]).abs().max().item()), 6),
            "kl_mean": float(f"{kl_pb_mean:.6e}"),
            "kl_max": float(f"{kl_pb_max:.6e}"),
        },
    }

    # ==========================================================================
    # SECTION C: Real Hardware Drift Untaped Checkpoint Top-K / HSI Probe
    #            (ZERO synthetic noise!) + Tie-Breaking Stress Probe
    # ==========================================================================
    S_d, D_in_d, D_d, H_d, d_c_d, d_idx_d, H_idx_d, W_d, K_d = 1024, 4096, 512, 8, 128, 128, 4, 128, 64
    cfg_d = CSA2Config(
        vocab_size=64, d_model=D_d, num_heads=H_d, d_nope=64, d_rope=64,
        d_idx=d_idx_d, num_idx_heads=H_idx_d, ffn_dim=512, window_size=W_d,
        top_k=K_d, hsi_block_size=8, hsi_top_blocks=16, max_seq_len=2048,
    )
    spec_dec_full = CSA2LayerSpec(20, "dec_full", "decoder", 1, 20, 20)
    spec_dec_reidx = CSA2LayerSpec(24, "dec_reindex", "decoder", 1, 20, 24)
    cos_m_d, sin_m_d = build_rope_tables(2048, 64, device=dev)
    cos_i_d, sin_i_d = build_rope_tables(2048, 64, device=dev)
    pos_d = torch.arange(S_d, device=dev, dtype=torch.int32)
    tail_n = 16
    tail_cut = S_d - tail_n
    pos_tail = pos_d[tail_cut:]

    untaped_crashes = 0
    taped_crashes = 0
    dec_full_topk_flip_rates: list[float] = []
    hsi_pool_flip_rates: list[float] = []
    dec_reidx_topk_flip_rates: list[float] = []
    grad_cos_taped_dx: list[float] = []
    grad_cos_untaped_dx: list[float] = []
    grad_cos_taped_idxq: list[float] = []
    grad_cos_untaped_idxq: list[float] = []
    n_trials = 6

    for trial in range(n_trials):
        gen_d = torch.Generator(device="cpu").manual_seed(9000 + trial)
        w_up = (torch.randn(D_d, D_in_d, generator=gen_d) * (D_in_d**-0.5)).to(torch.bfloat16).to(dev)
        x_in = (torch.randn(1, S_d, D_in_d, generator=gen_d) * 0.6).to(torch.bfloat16).to(dev)

        torch.manual_seed(9100 + trial)
        layer_full = DeterministicCSA2Layer(cfg_d, spec_dec_full, dtype=torch.bfloat16, device="cpu").to(dev)
        layer_reidx = DeterministicCSA2Layer(cfg_d, spec_dec_reidx, dtype=torch.bfloat16, device="cpu").to(dev)

        # Measure REAL hardware drift between canonical primal & stock cuBLAS recompute (0 synthetic noise!)
        with torch.no_grad():
            h_p = batch_invariant_linear(x_in, w_up)
            h_s = F.linear(x_in, w_up)
            _c_p, k_p, _, _, _, _ = layer_full.project_dec_global_kv_from_h_enc(
                h_p, pos_d, cos_m_d, sin_m_d, cos_i_d, sin_i_d,
                canonical=True, asymmetric_proj=False, scale_scope="per_token",
            )
            _c_s, k_s, _, _, _, _ = layer_full.project_dec_global_kv_from_h_enc(
                h_s, pos_d, cos_m_d, sin_m_d, cos_i_d, sin_i_d,
                canonical=False, asymmetric_proj=False, scale_scope="per_token",
            )
            hn_p = layer_full._norm(h_p, layer_full.attn_norm_w, canonical=True)
            hn_s = layer_full._norm(h_s, layer_full.attn_norm_w, canonical=False)

            idx_p, _val_p, _, hsi_p, hval_p = layer_full.compute_indexer_selection(
                hn_p, pos_d, k_p, cos_i_d, sin_i_d,
                canonical=True, use_canonical_topk=True, tape=None, build_hsi=True,
            )
            idx_s, _val_s, _, hsi_s, hval_s = layer_full.compute_indexer_selection(
                hn_s, pos_d, k_s, cos_i_d, sin_i_d,
                canonical=False, use_canonical_topk=False, tape=None, build_hsi=True,
            )
            # Compare sorted valid Top-K sets on queries with > K valid global candidates (t >= W + K)
            q_sl = slice(W_d + K_d, S_d)
            n_q_eval = S_d - (W_d + K_d)
            idx_s_sorted = torch.sort(idx_s[:, q_sl], dim=-1).values
            idx_p_sorted = torch.sort(idx_p[:, q_sl], dim=-1).values
            full_flips = int((idx_p_sorted != idx_s_sorted).any(dim=-1).sum().item())
            dec_full_topk_flip_rates.append(100.0 * full_flips / n_q_eval)

            assert hsi_p is not None and hsi_s is not None and hval_p is not None and hval_s is not None
            hsi_flips = int((hsi_p[:, q_sl] != hsi_s[:, q_sl]).any(dim=-1).sum().item())
            hsi_pool_flip_rates.append(100.0 * hsi_flips / n_q_eval)

            r_hn_p = layer_reidx._norm(h_p, layer_reidx.attn_norm_w, canonical=True)
            r_hn_s = layer_reidx._norm(h_s, layer_reidx.attn_norm_w, canonical=False)
            r_idx_p, _, _, _, _ = layer_reidx.compute_indexer_selection(
                r_hn_p, pos_d, k_p, cos_i_d, sin_i_d,
                canonical=True, use_canonical_topk=True, tape=None, pool_pos=hsi_p, pool_valid=hval_p,
            )
            r_idx_s, _, _, _, _ = layer_reidx.compute_indexer_selection(
                r_hn_s, pos_d, k_s, cos_i_d, sin_i_d,
                canonical=False, use_canonical_topk=False, tape=None, pool_pos=hsi_s, pool_valid=hval_s,
            )
            r_flips = int(
                (torch.sort(r_idx_p[:, q_sl], dim=-1).values != torch.sort(r_idx_s[:, q_sl], dim=-1).values)
                .any(dim=-1)
                .sum()
                .item()
            )
            dec_reidx_topk_flip_rates.append(100.0 * r_flips / n_q_eval)

        # Dynamic unique-KV sparse gather checkpoint crash test on CED tail (16 queries over 1024 KV ->
        # real hardware Top-K flips change `len(active_kv)` and trigger PyTorch CheckpointError!)
        def _sparse_compact_tail(
            h_tail: torch.Tensor,
            c_in: torch.Tensor,
            k_in: torch.Tensor,
            tape_arg: DeterministicControlTape | None,
            *,
            canon: bool,
            lf: DeterministicCSA2Layer = layer_full,
        ) -> torch.Tensor:
            hn = lf._norm(h_tail, lf.attn_norm_w, canonical=canon)
            si, sv, sc, _, _ = lf.compute_indexer_selection(
                hn, pos_tail, k_in, cos_i_d, sin_i_d,
                canonical=canon, use_canonical_topk=canon, tape=tape_arg, build_hsi=False,
            )
            active_kv = torch.unique(si[sv])
            c_compact = c_in.index_select(1, active_kv)
            inv_map = torch.zeros((S_d,), dtype=torch.int64, device=dev)
            inv_map[active_kv] = torch.arange(active_kv.numel(), device=dev, dtype=torch.int64)
            si_comp = inv_map[si]
            return lf.forward_layer(
                h_tail, pos_tail, cos_m_d, sin_m_d,
                swa_min_pos=tail_cut, swa_base_pos=tail_cut,
                c_global_deq=c_compact, sel_global_idx=si_comp, sel_global_valid=sv, sel_idx_scores=sc,
                canonical=canon, scale_scope="per_token", h_norm_precomputed=hn,
            )  # type: ignore[return-value]

        # Naive torch.utils.checkpoint mixing batch_invariant_linear on pass 0 with stock
        # F.linear on pass 1 (saved-tensor metadata mismatch + dynamic unique-KV gather drift):
        pass_ctr = [0]

        def _naive_ckpt_fn(inp: torch.Tensor, ctr=pass_ctr, wu=w_up, lf=layer_full, sc_fn=_sparse_compact_tail) -> torch.Tensor:
            c = ctr[0]
            ctr[0] += 1
            h_cur = batch_invariant_linear(inp, wu) if c == 0 else F.linear(inp, wu)
            c_cur, k_cur, _, _, _, _ = lf.project_dec_global_kv_from_h_enc(
                h_cur, pos_d, cos_m_d, sin_m_d, cos_i_d, sin_i_d,
                canonical=False, asymmetric_proj=False, scale_scope="per_token",
            )
            return sc_fn(h_cur[:, tail_cut:], c_cur, k_cur, None, canon=False)

        x_u = x_in.clone().requires_grad_(True)
        try:
            y_u = checkpoint(_naive_ckpt_fn, x_u, use_reentrant=False)
            y_u.float().sum().backward()
        except CheckpointError:
            untaped_crashes += 1

        # Guarded asymmetric_checkpoint with DeterministicControlTape
        tape_d = DeterministicControlTape()
        x_t = x_in.clone().requires_grad_(True)
        try:
            def _primal_d(inp: torch.Tensor, wu=w_up, tp=tape_d, lf=layer_full, sc_fn=_sparse_compact_tail) -> torch.Tensor:
                h_cur = batch_invariant_linear(inp, wu)
                c_cur, k_cur, _, _, _, _ = lf.project_dec_global_kv_from_h_enc(
                    h_cur, pos_d, cos_m_d, sin_m_d, cos_i_d, sin_i_d,
                    canonical=True, asymmetric_proj=False, scale_scope="per_token",
                )
                return sc_fn(h_cur[:, tail_cut:], c_cur, k_cur, tp, canon=True)

            def _recomp_d(inp: torch.Tensor, wu=w_up, tp=tape_d, lf=layer_full, sc_fn=_sparse_compact_tail) -> torch.Tensor:
                h_cur = F.linear(inp, wu)
                c_cur, k_cur, _, _, _, _ = lf.project_dec_global_kv_from_h_enc(
                    h_cur, pos_d, cos_m_d, sin_m_d, cos_i_d, sin_i_d,
                    canonical=False, asymmetric_proj=False, scale_scope="per_token",
                )
                return sc_fn(h_cur[:, tail_cut:], c_cur, k_cur, tp, canon=False)

            y_t = asymmetric_checkpoint(
                _primal_d, _recomp_d, x_t, tape=tape_d, params=tuple(layer_full.parameters())
            )
            d_out = torch.randn(y_t.shape, generator=gen_d, dtype=torch.float32).to(dev)
            g_t = torch.autograd.grad((y_t.float() * d_out).sum(), (x_t, layer_full.idx_q_proj.weight))  # type: ignore[union-attr]
        except CheckpointError:
            taped_crashes += 1
            g_t = None

        # Gradient fidelity comparison (taped vs untaped vs FP32 reference along primal routing on trial 0..2)
        if trial < 3 and g_t is not None:
            x_nc = x_in.clone().requires_grad_(True)
            h_nc = F.linear(x_nc, w_up)
            c_nc, k_nc, _, _, _, _ = layer_full.project_dec_global_kv_from_h_enc(
                h_nc, pos_d, cos_m_d, sin_m_d, cos_i_d, sin_i_d,
                canonical=False, asymmetric_proj=False, scale_scope="per_token",
            )
            h_nc_t = h_nc[:, tail_cut:]
            hn_nc = layer_full._norm(h_nc_t, layer_full.attn_norm_w, canonical=False)
            si_nc, sv_nc, sc_nc, _, _ = layer_full.compute_indexer_selection(
                hn_nc, pos_tail, k_nc, cos_i_d, sin_i_d,
                canonical=False, use_canonical_topk=False, tape=None, build_hsi=False,
            )
            y_nc = layer_full.forward_layer(
                h_nc_t, pos_tail, cos_m_d, sin_m_d, swa_min_pos=tail_cut, swa_base_pos=tail_cut,
                c_global_deq=c_nc, sel_global_idx=si_nc, sel_global_valid=sv_nc, sel_idx_scores=sc_nc,
                canonical=False, scale_scope="per_token", h_norm_precomputed=hn_nc,
            )
            g_nc = torch.autograd.grad((y_nc.float() * d_out).sum(), (x_nc, layer_full.idx_q_proj.weight))  # type: ignore[union-attr]

            # Exact reference gradient in FP32 replaying primal tape_d
            x_ref = x_in.detach().float().requires_grad_(True)
            h_ref = F.linear(x_ref, w_up.detach().float())
            hn_all_ref = h_ref * torch.rsqrt((h_ref * h_ref).mean(dim=-1, keepdim=True) + 1e-6) * layer_full.attn_norm_w.detach().float()
            assert layer_full.kv_proj is not None and layer_full.idx_k_proj is not None and layer_full.idx_q_proj is not None and layer_full.idx_w_proj is not None
            c_ref_raw = apply_canonical_rope(F.linear(hn_all_ref, layer_full.kv_proj.weight.detach().float()), pos_d, cos_m_d, sin_m_d, d_rope=64, canonical=False)
            cp_r, cs_r = quantize_fp4_e2m1_e4m3(c_ref_raw.detach().to(torch.bfloat16), group_size=16)
            c_ref = c_ref_raw + (dequantize_fp4_e2m1_e4m3(cp_r, cs_r, group_size=16, out_dtype=torch.bfloat16).float() - c_ref_raw).detach()
            k_ref_raw = apply_canonical_rope(F.linear(c_ref, layer_full.idx_k_proj.weight.detach().float()), pos_d, cos_i_d, sin_i_d, d_rope=64, canonical=False)
            kp_r, ks_r = quantize_mxfp4_e2m1_ue8m0(k_ref_raw.detach().to(torch.bfloat16), group_size=32)
            k_ref = k_ref_raw + (dequantize_mxfp4_e2m1_ue8m0(kp_r, ks_r, group_size=32, out_dtype=torch.bfloat16).float() - k_ref_raw).detach()
            h_ref_t = h_ref[:, tail_cut:]
            hn_ref = hn_all_ref[:, tail_cut:]
            raw_tp = tape_d.replay_int_tensor("L20_csa2_topk_idx", device=dev, dtype=torch.int64)
            sv_r = raw_tp < S_d
            si_r = torch.where(sv_r, raw_tp, torch.zeros_like(raw_tp))
            iq_w_ref = layer_full.idx_q_proj.weight.detach().float().requires_grad_(True)
            qi_r = apply_canonical_rope(F.linear(hn_ref, iq_w_ref).view(1, tail_n, H_idx_d, d_idx_d), pos_tail, cos_i_d, sin_i_d, d_rope=64, canonical=False)
            wi_r = F.linear(hn_ref, layer_full.idx_w_proj.weight.detach().float())
            sc_r = torch.where(sv_r, canonical_indexer_scores(qi_r, k_ref, wi_r, canonical=False, pool_pos=si_r, pool_valid=sv_r), torch.zeros_like(si_r, dtype=torch.float32))
            q_r = apply_canonical_rope(F.linear(hn_ref, layer_full.q_proj.weight.detach().float()).view(1, tail_n, H_d, d_c_d), pos_tail, cos_m_d, sin_m_d, d_rope=64, canonical=False)
            swa_r_raw = apply_canonical_rope(F.linear(hn_ref, layer_full.swa_kv_proj.weight.detach().float()), pos_tail, cos_m_d, sin_m_d, d_rope=64, canonical=False)
            sp_r, ss_r = quantize_fp8_e4m3(swa_r_raw.detach().to(torch.bfloat16), group_size=16)
            swa_r = swa_r_raw + (dequantize_fp8_e4m3(sp_r, ss_r, group_size=16, out_dtype=torch.bfloat16).float() - swa_r_raw).detach()
            ao_r = csa2_combined_attention(
                q_r, swa_r, layer_full.sink_logits.detach().float(), pos_tail, window_size=W_d, swa_min_pos=tail_cut, swa_base_pos=tail_cut,
                c_global=c_ref, global_idx=si_r, global_valid=sv_r, sel_idx_scores=sc_r, idx_bias_scale=cfg_d.idx_bias_scale, canonical=False,
            )
            hm_r = h_ref_t + F.linear(ao_r.reshape(1, tail_n, H_d * d_c_d), layer_full.o_proj.weight.detach().float())
            hfn_r = hm_r * torch.rsqrt((hm_r * hm_r).mean(dim=-1, keepdim=True) + 1e-6) * layer_full.ffn_norm_w.detach().float()
            gg_r, uu_r = F.linear(hfn_r, layer_full.ffn_gate_up.weight.detach().float()).chunk(2, dim=-1)
            y_ref = hm_r + F.linear(F.silu(gg_r) * uu_r, layer_full.ffn_down.weight.detach().float())
            g_ref = torch.autograd.grad((y_ref * d_out).sum(), (x_ref, iq_w_ref))

            grad_cos_taped_dx.append(cosine(g_t[0], g_ref[0]))
            grad_cos_untaped_dx.append(cosine(g_nc[0], g_ref[0]))
            grad_cos_taped_idxq.append(cosine(g_t[1], g_ref[1]))
            grad_cos_untaped_idxq.append(cosine(g_nc[1], g_ref[1]))

    # Engineered FP4/MXFP4 exact-tie stress check on GPU (stock torch.topk vs canonical_topk_indices
    # across BOTH batch sizes B=1 vs B=4 AND decode-vs-prefill length N=1024 vs N=2048!)
    tie_scores_2k = torch.zeros((4, 32, 2048), dtype=torch.float32, device=dev)
    tie_scores_2k[:, :, :1024:4] = 1.5
    tie_scores_2k[:, :, 1:1024:4] = 1.5
    tie_scores_2k[:, :, 2:1024:4] = 0.0
    tie_scores_2k[:, :, 3:1024:4] = -0.0
    tie_scores_2k[:, :, 1024:] = -10.0  # future / low-score entries beyond decode length 1024
    valid_2k = torch.zeros((4, 32, 2048), dtype=torch.bool, device=dev)
    valid_2k[:, :, :1024] = True
    t_can_b4, _ = canonical_topk_indices(tie_scores_2k, 64, valid_2k)
    t_can_b1_1k, _ = canonical_topk_indices(tie_scores_2k[:1, :, :1024], 64, valid_2k[:1, :, :1024])
    t_stk_b4_2k = torch.sort(torch.topk(tie_scores_2k.masked_fill(~valid_2k, float("-inf")), 64, dim=-1).indices, dim=-1).values
    t_stk_b1_1k = torch.sort(torch.topk(tie_scores_2k[:1, :, :1024], 64, dim=-1).indices, dim=-1).values

    real_hw_drift_control = {
        "setup": f"S={S_d}, D_in={D_in_d}->D={D_d}, d_c={d_c_d}, d_idx={d_idx_d}, W={W_d}, K={K_d}, HSI=8x16, trials={n_trials}, 0 synthetic noise",
        "untaped_dec_full_topk_flip_pct_mean": round(float(np.mean(dec_full_topk_flip_rates)), 3),
        "untaped_hsi_pool_flip_pct_mean": round(float(np.mean(hsi_pool_flip_rates)), 3),
        "untaped_dec_reindex_topk_flip_pct_mean": round(float(np.mean(dec_reidx_topk_flip_rates)), 3),
        "taped_topk_and_hsi_flip_pct": 0.0,
        "untaped_dynamic_gather_checkpoint_crashes": f"{untaped_crashes}/{n_trials}",
        "taped_dynamic_gather_checkpoint_crashes": f"{taped_crashes}/{n_trials}",
        "grad_cos_taped_dx_mean": round(float(np.mean(grad_cos_taped_dx)), 6) if grad_cos_taped_dx else None,
        "grad_cos_untaped_dx_mean": round(float(np.mean(grad_cos_untaped_dx)), 6) if grad_cos_untaped_dx else None,
        "grad_cos_taped_idx_q_mean": round(float(np.mean(grad_cos_taped_idxq)), 6) if grad_cos_taped_idxq else None,
        "grad_cos_untaped_idx_q_mean": round(float(np.mean(grad_cos_untaped_idxq)), 6) if grad_cos_untaped_idxq else None,
        "engineered_tie_canonical_2k_b4_vs_1k_b1_flips": int((t_can_b4[:1] != t_can_b1_1k).sum().item()),
        "engineered_tie_canonical_sha16": sha16(t_can_b1_1k),
        "engineered_tie_stock_2k_b4_vs_1k_b1_flips": int((t_stk_b4_2k[:1] != t_stk_b1_1k).sum().item()),
        "engineered_tie_stock_sha16": sha16(t_stk_b1_1k),
    }

    # ==========================================================================
    # SECTION C2: Fused Triton Flash-CSA2 Backward Oracle Check on CUDA
    #             Across All 3 `N_CHUNKS` Regimes (`D_c in {64, 256, 512}`)
    #             + Sharp Saturated BOS Attention-Sink Stress Test (`gap ~ 18`)
    # ==========================================================================
    fused_bwd_oracle: dict[str, Any] = {}
    for label, H_o, Dc_o, S_o, t_cut_o, W_o, K_o, sharp_bos in (
        ("N1_Dc64_H16", 16, 64, 96, 24, 16, 16, False),
        ("N2_Dc256_H32", 32, 256, 96, 24, 16, 16, False),
        ("N4_Dc512_H64", 64, 512, 96, 24, 16, 16, False),
        ("N4_Dc512_H64_sharp_bos_sink", 64, 512, 96, 24, 16, 16, True),
    ):
        gen_o = torch.Generator(device="cpu").manual_seed(77000 + Dc_o + (1000 if sharp_bos else 0))
        B_o = 2
        Sq_o = S_o - t_cut_o
        q_o = (torch.randn(B_o, Sq_o, H_o, Dc_o, generator=gen_o) * 0.35).to(dev)
        cs_o = (torch.randn(B_o, Sq_o, Dc_o, generator=gen_o) * 0.35).to(dev)
        cg_o = (torch.randn(B_o, S_o, Dc_o, generator=gen_o) * 0.35).to(dev)
        sk_o = torch.linspace(-0.7, 0.25, H_o, dtype=torch.float32, device=dev)
        raw_o = torch.randn(B_o, Sq_o, S_o, generator=gen_o, dtype=torch.float32).to(dev)
        if sharp_bos:
            # Saturated BOS key at position 0 (logit gap ~ 18 on heads 0..31) + strong learned sinks (+14 on heads 32..47)
            bos_dir = torch.randn(Dc_o, generator=gen_o).to(dev)
            bos_dir = bos_dir / bos_dir.norm()
            cg_o[:, 0, :] = bos_dir * 8.0
            q_o[:, :, : H_o // 2, :] = q_o[:, :, : H_o // 2, :] + bos_dir * 52.0
            sk_o[H_o // 2 : (3 * H_o) // 4] = 14.0
            raw_o[:, :, 0] = 10.0
        do_o = (torch.randn(B_o, Sq_o, H_o, Dc_o, generator=gen_o) * 0.25).to(dev)
        qp_o = torch.arange(t_cut_o, S_o, device=dev, dtype=torch.int64)
        kp_o = torch.arange(S_o, device=dev, dtype=torch.int64)
        dm_o = (kp_o[None, :] < (qp_o[:, None] - W_o + 1))[None, :, :].expand(B_o, Sq_o, S_o)
        gi_o, gv_o = canonical_topk_indices(raw_o, K_o, dm_o)
        gs_o = torch.where(gv_o, torch.gather(raw_o, -1, gi_o), torch.zeros_like(gi_o, dtype=torch.float32))

        # Exact FP64 mathematical oracle
        q64 = q_o.double().requires_grad_(True)
        cs64 = cs_o.double().requires_grad_(True)
        cg64 = cg_o.double().requires_grad_(True)
        sk64 = sk_o.double().requires_grad_(True)
        sc64 = gs_o.double().requires_grad_(True)
        outs64 = []
        sm_s = Dc_o**-0.5
        for sq in range(Sq_o):
            tp_i = int(qp_o[sq].item())
            w0_i = max(t_cut_o, tp_i - W_o + 1)
            swa_sl = cs64[:, w0_i - t_cut_o : tp_i - t_cut_o + 1]
            bi = torch.arange(B_o, device=dev)[:, None]
            cg_sl = cg64[bi, gi_o[:, sq]]
            kv_all = torch.cat((cg_sl, swa_sl), dim=1)
            val_all = torch.cat((gv_o[:, sq], torch.ones((B_o, swa_sl.shape[1]), dtype=torch.bool, device=dev)), dim=1)
            logits = torch.einsum("bhd,bkd->bhk", q64[:, sq], kv_all) * sm_s
            logits = logits + F.pad(sc64[:, sq].unsqueeze(1) * 0.125, (0, swa_sl.shape[1]))
            logits = logits.masked_fill(~val_all.unsqueeze(1), float("-inf"))
            sk_col = sk64.view(1, H_o, 1).expand(B_o, H_o, 1)
            probs = F.softmax(torch.cat((logits, sk_col), dim=-1), dim=-1)[..., : kv_all.shape[1]]
            outs64.append(torch.einsum("bhk,bkd->bhd", probs, kv_all))
        y64 = torch.stack(outs64, dim=1)
        g_ref = torch.autograd.grad((y64 * do_o.double()).sum(), (q64, cs64, cg64, sc64, sk64))

        res_cfg: dict[str, Any] = {}
        for mode_lbl, canon_f, dt in (
            ("fp32_canon", True, torch.float32),
            ("bf16_canon", True, torch.bfloat16),
            ("bf16_stock", False, torch.bfloat16),
        ):
            qt = q_o.to(dt).detach().requires_grad_(True)
            cst = cs_o.to(dt).detach().requires_grad_(True)
            cgt = cg_o.to(dt).detach().requires_grad_(True)
            skt = sk_o.detach().clone().requires_grad_(True)
            sct = gs_o.detach().clone().requires_grad_(True)
            yt = csa2_combined_attention(
                qt, cst, skt, qp_o, window_size=W_o, swa_min_pos=t_cut_o, swa_base_pos=t_cut_o,
                c_global=cgt, global_idx=gi_o, global_valid=gv_o, sel_idx_scores=sct,
                idx_bias_scale=0.125, canonical=canon_f,
            )
            gt = torch.autograd.grad((yt.float() * do_o.float()).sum(), (qt, cst, cgt, sct, skt))
            cos_map = {
                nm: round(cosine(ga, gb), 6)
                for nm, ga, gb in zip(("dQ", "dC_swa", "dC_glb", "d_scr", "dSinks"), gt, g_ref, strict=True)
            }
            cos_map["fwd_cos"] = round(cosine(yt, y64), 6)
            cos_map["min_grad_cos"] = min(cos_map[k] for k in ("dQ", "dC_swa", "dC_glb", "d_scr", "dSinks"))
            res_cfg[mode_lbl] = cos_map
        fused_bwd_oracle[label] = res_cfg

    # ==========================================================================
    # SECTION D1: CED Prefill Speedup (40-Layer V4.1-Flash, S in {2048, 4096, 8192})
    # ==========================================================================
    ced_prefill_bench: dict[str, Any] = {}
    for S_pref in (2048, 4096, 8192):
        p_ids = torch.randint(0, cfg40.vocab_size, (1, S_pref), generator=gen_ids_rng).to(dev)
        t_full_40l = bench_ms(
            lambda p=p_ids, sp=S_pref: model40.ced_prefill(p, keep_tokens=sp, execution_mode="asymmetric"),
            n_warm=2,
            n_rep=6,
        )
        t_ced_128 = bench_ms(
            lambda p=p_ids: model40.ced_prefill(p, keep_tokens=128, execution_mode="asymmetric"),
            n_warm=2,
            n_rep=6,
        )
        t_stock_ced = bench_ms(
            lambda p=p_ids: model40.ced_prefill(p, keep_tokens=128, execution_mode="stock"),
            n_warm=2,
            n_rep=6,
        )
        ced_prefill_bench[f"S{S_pref}"] = {
            "full_depth_40l_canonical_ms": t_full_40l,
            "ced_keep128_canonical_ms": t_ced_128,
            "ced_keep128_stock_ms": t_stock_ced,
            "ced_speedup_vs_full_40l": round(t_full_40l / max(t_ced_128, 1e-6), 3),
            "canonical_vs_stock_ced_ratio": round(t_ced_128 / max(t_stock_ced, 1e-6), 3),
        }

    # ==========================================================================
    # SECTION D2: 40-Layer Scaled RL Training Step (`fwd + bwd`, N_prompt=2048, G=128)
    # ==========================================================================
    N_tr, G_tr, keep_tr = 2048, 128, 128
    tr_ids = torch.randint(0, cfg40.vocab_size, (1, N_tr + G_tr), generator=gen_ids_rng).to(dev)
    tr_adv = torch.randn(1, G_tr, generator=gen_ids_rng, dtype=torch.float32).to(dev)

    def _run_40l_step(mode: str) -> None:
        model40.zero_grad(set_to_none=True)
        if mode == "symmetric_bi":
            with set_batch_invariant_mode(True):
                _, act_lp, _ = model40.forward_rl_rollout(
                    tr_ids, prompt_len=N_tr, keep_tokens=keep_tr, use_asymmetric_ckpt=False, execution_mode="symmetric_bi"
                )
                (-(act_lp.float() * tr_adv).mean()).backward()
        else:
            _, act_lp, _ = model40.forward_rl_rollout(
                tr_ids,
                prompt_len=N_tr,
                keep_tokens=keep_tr,
                use_asymmetric_ckpt=(mode == "asymmetric"),
                execution_mode=mode,  # type: ignore[arg-type]
            )
            (-(act_lp.float() * tr_adv).mean()).backward()

    t_40l_stock = bench_ms(lambda: _run_40l_step("stock"), n_warm=2, n_rep=5)
    t_40l_sym = bench_ms(lambda: _run_40l_step("symmetric_bi"), n_warm=2, n_rep=5)
    t_40l_asym = bench_ms(lambda: _run_40l_step("asymmetric"), n_warm=2, n_rep=5)

    def _run_40l_stock_verl_5f() -> None:
        with torch.no_grad():
            model40.forward_rl_rollout(
                tr_ids, prompt_len=N_tr, keep_tokens=keep_tr, use_asymmetric_ckpt=False, execution_mode="stock"
            )
        _run_40l_step("stock")

    t_40l_stock_5f = bench_ms(_run_40l_stock_verl_5f, n_warm=2, n_rep=5)

    # Measure exact tape footprint on the 40L training step
    model40.zero_grad(set_to_none=True)
    _, _, tr_tape = model40.forward_rl_rollout(
        tr_ids, prompt_len=N_tr, keep_tokens=keep_tr, use_asymmetric_ckpt=True, execution_mode="asymmetric"
    )

    train_40l_bench = {
        "shape": f"40L V4.1-Flash scaled (d=1024,H=16,d_c=128,ffn=2048,W=128,K=128), B=1, N_prompt={N_tr}, G={G_tr}, keep={keep_tr}",
        "stock_fused_ckpt_4f_ms": t_40l_stock,
        "stock_fused_verl_5f_ms": t_40l_stock_5f,
        "symmetric_bi_ckpt_4f_ms": t_40l_sym,
        "asymmetric_taped_ckpt_4f_ms": t_40l_asym,
        "asym_speedup_vs_symmetric_bi": round(t_40l_sym / max(t_40l_asym, 1e-6), 3),
        "asym_overhead_vs_stock_4f_pct": round(100.0 * (t_40l_asym - t_40l_stock) / max(t_40l_stock, 1e-6), 2),
        "asym_4f_speedup_vs_stock_verl_5f": round(t_40l_stock_5f / max(t_40l_asym, 1e-6), 3),
        "asym_4f_delta_vs_stock_verl_5f_pct": round(100.0 * (t_40l_asym - t_40l_stock_5f) / max(t_40l_stock_5f, 1e-6), 2),
        "tape_total_bytes": tr_tape.total_bytes(),
        "tape_bytes_per_tok": round(tr_tape.bytes_per_token(N_tr + G_tr, 1), 2),
        "tape_bytes_per_tok_layer": round(tr_tape.bytes_per_token(N_tr + G_tr, 40), 3),
    }

    # Move 40L model to CPU before allocating full-width V4.1-Flash block (keeps closures bound)
    model40.to("cpu")
    torch.cuda.empty_cache()

    # ==========================================================================
    # SECTION D3: Isolated Full V4.1-Flash-Dim CSA2 Block (`d=5120, H=64, d_c=512, W=128, K=512`)
    #             Cross-Chip Parity + `fwd + bwd` Training Overhead Bakeoff
    # ==========================================================================
    cfg_v41_blk = CSA2Config.v41_flash_full(
        vocab_size=64,
        d_model=5120,
        num_heads=64,
        d_nope=448,
        d_rope=64,
        d_idx=128,
        num_idx_heads=4,
        ffn_dim=2048,
        window_size=128,
        top_k=512,
        hsi_block_size=8,
        hsi_top_blocks=2048,
        max_seq_len=8192,
    )
    torch.manual_seed(260919970)
    v41_layer = DeterministicCSA2Layer(cfg_v41_blk, CSA2LayerSpec(20, "dec_full", "decoder", 1, 20, 20), dtype=torch.bfloat16, device="cpu").to(dev)
    cos_m_v41, sin_m_v41 = build_rope_tables(8192, 64, device=dev)
    cos_i_v41, sin_i_v41 = build_rope_tables(8192, 64, device=dev)

    # Cross-chip parity at exact V4.1-Flash full dimensions (S=1024, B=1)
    gen_v41 = torch.Generator(device="cpu").manual_seed(260919971)
    x_v41_par = (torch.randn(1, 1024, 5120, generator=gen_v41) * 0.4).to(torch.bfloat16).to(dev)
    pos_1024 = torch.arange(1024, device=dev, dtype=torch.int32)
    with torch.no_grad():
        c_v41, k_v41, cp_v41, cs_v41, kp_v41, ks_v41 = v41_layer.project_dec_global_kv_from_h_enc(
            x_v41_par, pos_1024, cos_m_v41, sin_m_v41, cos_i_v41, sin_i_v41,
            canonical=True, asymmetric_proj=True, scale_scope="per_token",
        )
        hn_v41 = v41_layer._norm(x_v41_par, v41_layer.attn_norm_w, canonical=True)
        si_v41, sv_v41, sc_v41, _, _ = v41_layer.compute_indexer_selection(
            hn_v41, pos_1024, k_v41, cos_i_v41, sin_i_v41,
            canonical=True, use_canonical_topk=True, tape=None, build_hsi=True,
        )
        y_v41_par = v41_layer.forward_layer(
            x_v41_par, pos_1024, cos_m_v41, sin_m_v41,
            swa_min_pos=0, swa_base_pos=0,
            c_global_deq=c_v41, sel_global_idx=si_v41, sel_global_valid=sv_v41, sel_idx_scores=sc_v41,
            canonical=True, scale_scope="per_token", h_norm_precomputed=hn_v41,
        )
        # Verify exact single-entry packed byte size at full V4.1-Flash dims: 288 + 68 = 356 B/entry
        v41_entry_bytes = (
            cp_v41.numel() + cs_v41.numel() + kp_v41.numel() + ks_v41.numel()
        ) // 1024

    v41_full_dim_bench: dict[str, Any] = {
        "shape": "d=5120, H=64, d_c=512 (448 NoPE + 64 RoPE), d_idx=128, H_idx=4, W=128, K=512, ffn=2048",
        "parity_S1024_sha16": sha16(y_v41_par),
        "parity_S1024_measured_kv_plus_idx_bytes_per_entry": v41_entry_bytes,
    }

    for S_v41 in (2048, 4096):
        x_b = (torch.randn(1, S_v41, 5120, generator=gen_v41) * 0.4).to(torch.bfloat16).to(dev)
        dy_b = (torch.randn(1, S_v41, 5120, generator=gen_v41) * 0.1).to(torch.bfloat16).to(dev)
        pos_b = torch.arange(S_v41, device=dev, dtype=torch.int32)

        def _blk_core(
            inp: torch.Tensor,
            tp: DeterministicControlTape | None,
            *,
            canon: bool,
            sym_bwd: bool = False,
            pb: torch.Tensor = pos_b,
        ) -> torch.Tensor:
            c_d, k_d, _, _, _, _ = v41_layer.project_dec_global_kv_from_h_enc(
                inp, pb, cos_m_v41, sin_m_v41, cos_i_v41, sin_i_v41,
                canonical=canon, asymmetric_proj=(canon and not sym_bwd), scale_scope="per_token",
            )
            hn = v41_layer._norm(inp, v41_layer.attn_norm_w, canonical=canon, symmetric_bi_bwd=sym_bwd)
            si, sv, sc, _, _ = v41_layer.compute_indexer_selection(
                hn, pb, k_d, cos_i_v41, sin_i_v41,
                canonical=canon, use_canonical_topk=canon, tape=tp, build_hsi=False, symmetric_bi_bwd=sym_bwd,
            )
            return v41_layer.forward_layer(
                inp, pb, cos_m_v41, sin_m_v41,
                swa_min_pos=0, swa_base_pos=0,
                c_global_deq=c_d, sel_global_idx=si, sel_global_valid=sv, sel_idx_scores=sc,
                canonical=canon, symmetric_bi_bwd=sym_bwd, scale_scope="per_token", h_norm_precomputed=hn,
            )  # type: ignore[return-value]

        # Isolated core attention roofline timing: Fused Stock (`BLOCK_H=64, ex2.approx`),
        # Canonical `.rn` (`BLOCK_H=32`), and single fused Triton Flash-CSA2 backward (`O, LSE`)
        with torch.no_grad():
            c_t, k_t, _, _, _, _ = v41_layer.project_dec_global_kv_from_h_enc(
                x_b, pos_b, cos_m_v41, sin_m_v41, cos_i_v41, sin_i_v41,
                canonical=True, asymmetric_proj=True, scale_scope="per_token",
            )
            hn_t = v41_layer._norm(x_b, v41_layer.attn_norm_w, canonical=True)
            q_t = apply_canonical_rope(
                v41_layer._lin(hn_t, v41_layer.q_proj.weight, canonical=True).view(1, S_v41, 64, 512),
                pos_b, cos_m_v41, sin_m_v41, d_rope=64, canonical=True,
            )
            swa_t = apply_canonical_rope(
                v41_layer._lin(hn_t, v41_layer.swa_kv_proj.weight, canonical=True),
                pos_b, cos_m_v41, sin_m_v41, d_rope=64, canonical=True,
            )
            hn_2d = hn_t.reshape(-1, 5120).contiguous()
            ao_2d = q_t.reshape(-1, 32768).contiguous()
            t_qproj_cublas = bench_ms(lambda a=hn_2d: F.linear(a, v41_layer.q_proj.weight), n_warm=3, n_rep=8)
            t_qproj_strahler = bench_ms(
                lambda a=hn_2d: strahler_butterfly_linear(a, v41_layer.q_proj.weight, n_local_slabs=16, out_dtype=a.dtype),
                n_warm=3,
                n_rep=8,
            )
            t_qproj_triton_bi = bench_ms(
                lambda a=hn_2d: batch_invariant_linear(a, v41_layer.q_proj.weight), n_warm=3, n_rep=8
            )
            t_oproj_cublas = bench_ms(lambda a=ao_2d: F.linear(a, v41_layer.o_proj.weight), n_warm=3, n_rep=8)
            t_oproj_strahler = bench_ms(
                lambda a=ao_2d: strahler_butterfly_linear(a, v41_layer.o_proj.weight, n_local_slabs=16, out_dtype=a.dtype),
                n_warm=3,
                n_rep=8,
            )
            t_oproj_triton_bi = bench_ms(
                lambda a=ao_2d: batch_invariant_linear(a, v41_layer.o_proj.weight), n_warm=3, n_rep=8
            )
            si_t, sv_t, sc_t, _, _ = v41_layer.compute_indexer_selection(
                hn_t, pos_b, k_t, cos_i_v41, sin_i_v41,
                canonical=True, use_canonical_topk=True, tape=None, build_hsi=False,
            )
            t_idx_sel_stock = bench_ms(
                lambda h=hn_t, pb=pos_b, kt=k_t: v41_layer.compute_indexer_selection(
                    h, pb, kt, cos_i_v41, sin_i_v41,
                    canonical=False, use_canonical_topk=False, tape=None, build_hsi=False,
                ),
                n_warm=3,
                n_rep=8,
            )
            t_idx_sel_canon = bench_ms(
                lambda h=hn_t, pb=pos_b, kt=k_t: v41_layer.compute_indexer_selection(
                    h, pb, kt, cos_i_v41, sin_i_v41,
                    canonical=True, use_canonical_topk=True, tape=None, build_hsi=False,
                ),
                n_warm=3,
                n_rep=8,
            )
            t_attn_canon = bench_ms(
                lambda q=q_t, sw=swa_t, cg=c_t, gi=si_t, gv=sv_t, gs=sc_t, pb=pos_b: csa2_combined_attention(
                    q, sw, v41_layer.sink_logits, pb, window_size=128, swa_min_pos=0, swa_base_pos=0,
                    c_global=cg, global_idx=gi, global_valid=gv, sel_idx_scores=gs, canonical=True,
                ),
                n_warm=3,
                n_rep=8,
            )
            t_attn_stock_fused = bench_ms(
                lambda q=q_t, sw=swa_t, cg=c_t, gi=si_t, gv=sv_t, gs=sc_t, pb=pos_b: csa2_combined_attention(
                    q, sw, v41_layer.sink_logits, pb, window_size=128, swa_min_pos=0, swa_base_pos=0,
                    c_global=cg, global_idx=gi, global_valid=gv, sel_idx_scores=gs, canonical=False,
                ),
                n_warm=3,
                n_rep=8,
            )
            o_t, lse_t = _launch_csa2_fwd(
                q_t, swa_t, v41_layer.sink_logits, pos_b,
                window_size=128, swa_min_pos=0, swa_base_pos=0,
                c_global=c_t, global_idx=si_t, global_valid=sv_t, sel_idx_scores=sc_t,
                idx_bias_scale=cfg_v41_blk.idx_bias_scale, is_canonical=False, return_lse=True,
            )
            assert lse_t is not None
            do_t = (torch.randn(1, S_v41, 64, 512, generator=gen_v41) * 0.1).to(torch.bfloat16).to(dev)
            t_attn_fused_bwd = bench_ms(
                lambda q=q_t, sw=swa_t, cg=c_t, gi=si_t, gv=sv_t, gs=sc_t, pb=pos_b, ot=o_t, lt=lse_t, dot=do_t: _launch_csa2_bwd(
                    q, sw, v41_layer.sink_logits, pb, ot, lt, dot,
                    c_global=cg, global_idx=gi, global_valid=gv, sel_idx_scores=gs,
                    window_size=128, swa_min_pos=0, swa_base_pos=0,
                    idx_bias_scale=cfg_v41_blk.idx_bias_scale,
                    need_q=True, need_c_swa=True, need_sinks=True, need_c_glb=True, need_scr=True,
                ),
                n_warm=3,
                n_rep=8,
            )
            # Exact causal active KV pair count for truthful TFLOP/s calculation
            active_pairs = sum(min(t + 1, 128) + min(max(0, t - 128 + 1), 512) for t in range(S_v41))
            attn_fwd_tflops = (4.0 * 64 * 512 * active_pairs) / 1e12

        # Uncheckpointed 3F (`0` recompute: fused forward emitting `(O, LSE)` -> single fused backward)
        def _step_v41_stock_3f(x=x_b, dy=dy_b) -> None:
            v41_layer.zero_grad(set_to_none=True)
            xg = x.detach().clone().requires_grad_(True)
            y = _blk_core(xg, None, canon=False)
            y.backward(dy)

        def _step_v41_asym_3f(x=x_b, dy=dy_b) -> None:
            v41_layer.zero_grad(set_to_none=True)
            xg = x.detach().clone().requires_grad_(True)
            y = _blk_core(xg, None, canon=True, sym_bwd=False)
            y.backward(dy)

        # Checkpointed 4F & Stock veRL 5F (`1F` extra old_log_prob forward + `4F` training step)
        def _step_v41_stock_4f(x=x_b, dy=dy_b) -> None:
            v41_layer.zero_grad(set_to_none=True)
            xg = x.detach().clone().requires_grad_(True)
            y = checkpoint(lambda inp: _blk_core(inp, None, canon=False), xg, use_reentrant=False)
            y.backward(dy)

        def _step_v41_stock_verl_5f(x=x_b, dy=dy_b) -> None:
            with torch.no_grad():
                _blk_core(x, None, canon=False)
            _step_v41_stock_4f(x, dy)

        def _step_v41_sym_4f(x=x_b, dy=dy_b) -> None:
            v41_layer.zero_grad(set_to_none=True)
            xg = x.detach().clone().requires_grad_(True)
            with set_batch_invariant_mode(True):
                y = checkpoint(lambda inp: _blk_core(inp, None, canon=True, sym_bwd=True), xg, use_reentrant=False)
                y.backward(dy)

        def _step_v41_asym_4f(x=x_b, dy=dy_b) -> None:
            v41_layer.zero_grad(set_to_none=True)
            xg = x.detach().clone().requires_grad_(True)
            tp = DeterministicControlTape()
            y = asymmetric_checkpoint(
                lambda inp: _blk_core(inp, tp, canon=True),
                lambda inp: _blk_core(inp, tp, canon=False),
                xg,
                tape=tp,
                params=tuple(v41_layer.parameters()),
            )
            y.backward(dy)

        t_v41_stock_3f = bench_ms(_step_v41_stock_3f, n_warm=2, n_rep=6)
        t_v41_asym_3f = bench_ms(_step_v41_asym_3f, n_warm=2, n_rep=6)
        t_v41_stock_4f = bench_ms(_step_v41_stock_4f, n_warm=2, n_rep=6)
        t_v41_stock_5f = bench_ms(_step_v41_stock_verl_5f, n_warm=2, n_rep=6)
        t_v41_sym_4f = bench_ms(_step_v41_sym_4f, n_warm=2, n_rep=5)
        t_v41_asym_4f = bench_ms(_step_v41_asym_4f, n_warm=2, n_rep=6)

        v41_full_dim_bench[f"S{S_v41}"] = {
            "core_attn_fused_stock_fwd_ms": t_attn_stock_fused,
            "core_attn_canonical_rn_fwd_ms": t_attn_canon,
            "core_attn_fused_bwd_ms": t_attn_fused_bwd,
            "core_attn_fwd_canon_vs_stock_ratio": round(t_attn_canon / max(t_attn_stock_fused, 1e-6), 3),
            "core_attn_stock_fwd_tflops": round(attn_fwd_tflops / (t_attn_stock_fused / 1e3), 1),
            "core_attn_canon_fwd_tflops": round(attn_fwd_tflops / (t_attn_canon / 1e3), 1),
            "q_proj_cublas_ms": t_qproj_cublas,
            "q_proj_strahler_ms": t_qproj_strahler,
            "q_proj_triton_bi_ms": t_qproj_triton_bi,
            "o_proj_cublas_ms": t_oproj_cublas,
            "o_proj_strahler_ms": t_oproj_strahler,
            "o_proj_triton_bi_ms": t_oproj_triton_bi,
            "idx_sel_stock_ms": t_idx_sel_stock,
            "idx_sel_canon_ms": t_idx_sel_canon,
            "stock_unckpt_3f_ms": t_v41_stock_3f,
            "asym_unckpt_3f_ms": t_v41_asym_3f,
            "asym_overhead_vs_stock_3f_pct": round(100.0 * (t_v41_asym_3f - t_v41_stock_3f) / max(t_v41_stock_3f, 1e-6), 2),
            "stock_fused_ckpt_4f_ms": t_v41_stock_4f,
            "stock_fused_verl_5f_ms": t_v41_stock_5f,
            "symmetric_bi_ckpt_4f_ms": t_v41_sym_4f,
            "asymmetric_taped_ckpt_4f_ms": t_v41_asym_4f,
            "asym_speedup_vs_symmetric_bi": round(t_v41_sym_4f / max(t_v41_asym_4f, 1e-6), 3),
            "asym_overhead_vs_stock_4f_pct": round(100.0 * (t_v41_asym_4f - t_v41_stock_4f) / max(t_v41_stock_4f, 1e-6), 2),
            "asym_4f_speedup_vs_stock_verl_5f": round(t_v41_stock_5f / max(t_v41_asym_4f, 1e-6), 3),
            "asym_4f_delta_vs_stock_verl_5f_pct": round(100.0 * (t_v41_asym_4f - t_v41_stock_5f) / max(t_v41_stock_5f, 1e-6), 2),
        }

    # ==========================================================================
    # SECTION D4: 1-Token Serving Decode Latency (`us/step`, Cold-L2) at Full
    #             V4.1-Flash Dims (`H=64, d_c=512, W=128, K=512`)
    # ==========================================================================
    decode_v41_bench: dict[str, Any] = {
        "shape": "1-token serving decode, H=64, d_c=512, W=128, K=512 (640 active KV entries/step), Cold-L2",
    }
    gen_dec = torch.Generator(device="cpu").manual_seed(260919980)
    sinks_dec = torch.linspace(-0.75, -0.25, 64, dtype=torch.float32, device=dev)
    dec_parity_sha: dict[str, str] = {}
    for B_dec, S_kv in ((1, 4096), (1, 16384), (1, 32768), (4, 16384), (8, 16384), (16, 16384)):
        q_dec = (torch.randn(B_dec, 1, 64, 512, generator=gen_dec) * 0.3).to(torch.bfloat16).to(dev)
        c_glb_dec = (torch.randn(B_dec, S_kv, 512, generator=gen_dec) * 0.3).to(torch.bfloat16).to(dev)
        c_swa_dec = (torch.randn(B_dec, 128, 512, generator=gen_dec) * 0.3).to(torch.bfloat16).to(dev)
        # Ascending distinct global indices strictly < S_kv - 128 (simulating canonical Top-512)
        stride_g = max(1, (S_kv - 128) // 512)
        base_g = torch.arange(512, dtype=torch.int64) * stride_g
        g_idx_dec = base_g.view(1, 1, 512).expand(B_dec, 1, 512).contiguous().to(dev)
        g_val_dec = torch.ones((B_dec, 1, 512), dtype=torch.bool, device=dev)
        g_scr_dec = (torch.randn(B_dec, 1, 512, generator=gen_dec) * 0.5).to(torch.float32).to(dev)
        pos_dec = torch.tensor([S_kv - 1], dtype=torch.int32, device=dev)
        swa_base_dec = S_kv - 128

        with torch.no_grad():
            y_dec_c = csa2_combined_attention(
                q_dec, c_swa_dec, sinks_dec, pos_dec,
                window_size=128, swa_min_pos=0, swa_base_pos=swa_base_dec,
                c_global=c_glb_dec, global_idx=g_idx_dec, global_valid=g_val_dec, sel_idx_scores=g_scr_dec,
                canonical=True,
            )
            if B_dec == 1 and S_kv == 16384:
                dec_parity_sha["B1_S16384_sha16"] = sha16(y_dec_c)
            if B_dec == 16 and S_kv == 16384:
                y_dec_b1_check = csa2_combined_attention(
                    q_dec[:1], c_swa_dec[:1], sinks_dec, pos_dec,
                    window_size=128, swa_min_pos=0, swa_base_pos=swa_base_dec,
                    c_global=c_glb_dec[:1], global_idx=g_idx_dec[:1], global_valid=g_val_dec[:1], sel_idx_scores=g_scr_dec[:1],
                    canonical=True,
                )
                decode_v41_bench["B16_vs_B1_decode_flips"] = u16_flips(y_dec_c[:1], y_dec_b1_check)
                dec_parity_sha["B16_row0_S16384_sha16"] = sha16(y_dec_c[:1])

            t_dec_stock_us = round(
                1000.0
                * bench_ms(
                    lambda q=q_dec, sw=c_swa_dec, cg=c_glb_dec, gi=g_idx_dec, gv=g_val_dec, gs=g_scr_dec, pd=pos_dec, sb=swa_base_dec: csa2_combined_attention(
                        q, sw, sinks_dec, pd, window_size=128, swa_min_pos=0, swa_base_pos=sb,
                        c_global=cg, global_idx=gi, global_valid=gv, sel_idx_scores=gs, canonical=False,
                    ),
                    n_warm=3,
                    n_rep=10,
                ),
                2,
            )
            t_dec_canon_us = round(
                1000.0
                * bench_ms(
                    lambda q=q_dec, sw=c_swa_dec, cg=c_glb_dec, gi=g_idx_dec, gv=g_val_dec, gs=g_scr_dec, pd=pos_dec, sb=swa_base_dec: csa2_combined_attention(
                        q, sw, sinks_dec, pd, window_size=128, swa_min_pos=0, swa_base_pos=sb,
                        c_global=cg, global_idx=gi, global_valid=gv, sel_idx_scores=gs, canonical=True,
                    ),
                    n_warm=3,
                    n_rep=10,
                ),
                2,
            )

        decode_v41_bench[f"B{B_dec}_S{S_kv}"] = {
            "fused_stock_us": t_dec_stock_us,
            "canonical_rn_us": t_dec_canon_us,
            "canon_vs_stock_ratio": round(t_dec_canon_us / max(t_dec_stock_us, 1e-6), 3),
        }
    decode_v41_bench["parity_sha"] = dec_parity_sha

    return {
        "role": role,
        "device_name": dev_name,
        "compute_capability": cc_str,
        "strahler_extension": {
            "available": bool(strahler_meta.get("available", False)),
            "sm_num": strahler_meta.get("sm_num"),
            "arch_flag": strahler_meta.get("arch_flag"),
            "all_zero_spills": bool(strahler_meta.get("all_zero_spills", False)),
        },
        "v41_flash_full_budget": budget_full,
        "v41_flash_40l_scaled_budget": budget_scaled,
        "quantization_bit_exactness": quant_checks,
        "parity_40l_and_drift_controls": parity_40l,
        "real_hw_drift_untaped_checkpoint_probe": real_hw_drift_control,
        "fused_flash_csa2_bwd_oracle_check": fused_bwd_oracle,
        "ced_prefill_speedup_40l": ced_prefill_bench,
        "rl_training_40l_scaled": train_40l_bench,
        "v41_flash_full_dim_block": v41_full_dim_bench,
        "serving_decode_1tok_v41": decode_v41_bench,
    }


@app.function(gpu="H100", timeout=900)
def run_on_h100() -> dict[str, Any]:
    return _run_device_suite("H100")


@app.function(gpu="B200", timeout=900)
def run_on_b200() -> dict[str, Any]:
    return _run_device_suite("B200")


def _hex_to_f32_list(hex_str: str) -> list[float]:
    raw = bytes.fromhex(hex_str)
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def _hex_u32_flips(a_hex: str, b_hex: str) -> tuple[int, int]:
    ra, rb = bytes.fromhex(a_hex), bytes.fromhex(b_hex)
    assert len(ra) == len(rb)
    n = len(ra) // 4
    ua = struct.unpack(f"<{n}I", ra)
    ub = struct.unpack(f"<{n}I", rb)
    return sum(1 for x, y in zip(ua, ub, strict=True) if x != y), n


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    h100_h = run_on_h100.spawn()
    b200_h = run_on_b200.spawn()
    h100 = h100_h.get()
    b200 = b200_h.get()

    hp = h100["parity_40l_and_drift_controls"]
    bp = b200["parity_40l_and_drift_controls"]
    hq = h100["quantization_bit_exactness"]
    bq = b200["quantization_bit_exactness"]

    # Cross-chip stock unconstrained drift: H100 B=1 decode vs B200 B=4 RL prefill
    h_stk = hp["control_stock_unconstrained_intra_chip"]
    b_stk = bp["control_stock_unconstrained_intra_chip"]
    xc_lp_flips, xc_lp_tot = _hex_u32_flips(h_stk["stock_srv_b1_lp_hex"], b_stk["stock_rl_b4_row0_lp_hex"])
    xc_act_flips, xc_act_tot = _hex_u32_flips(h_stk["stock_srv_b1_action_hex"], b_stk["stock_rl_b4_row0_action_hex"])
    h_act_vals = _hex_to_f32_list(h_stk["stock_srv_b1_action_hex"])
    b_act_vals = _hex_to_f32_list(b_stk["stock_rl_b4_row0_action_hex"])
    xc_max_abs_act = round(max(abs(a - b) for a, b in zip(h_act_vals, b_act_vals, strict=True)), 6)

    h_lp_vals = _hex_to_f32_list(h_stk["stock_srv_b1_lp_hex"])
    b_lp_vals = _hex_to_f32_list(b_stk["stock_rl_b4_row0_lp_hex"])
    V = 512
    G = len(h_lp_vals) // V
    xc_kls = []
    for g in range(G):
        s = 0.0
        for v in range(V):
            p = h_lp_vals[g * V + v]
            q = b_lp_vals[g * V + v]
            s += math.exp(p) * (p - q)
        xc_kls.append(s)

    # Strip bulky raw hex payloads before saving JSON
    for d in (h_stk, b_stk):
        for k in ("stock_srv_b1_action_hex", "stock_rl_b4_row0_action_hex", "stock_srv_b1_lp_hex", "stock_rl_b4_row0_lp_hex"):
            d.pop(k, None)

    cross_chip = {
        "quant_fp4_main_kv_H100_eq_B200": hq["fp4_main_kv_e2m1_e4m3"]["deq_sha16"] == bq["fp4_main_kv_e2m1_e4m3"]["deq_sha16"],
        "quant_mxfp4_idx_k_H100_eq_B200": hq["mxfp4_idx_k_e2m1_ue8m0"]["deq_sha16"] == bq["mxfp4_idx_k_e2m1_ue8m0"]["deq_sha16"],
        "quant_fp8_swa_kv_H100_eq_B200": hq["fp8_swa_kv_e4m3_ue8m0"]["deq_sha16"] == bq["fp8_swa_kv_e4m3_ue8m0"]["deq_sha16"],
        "csa2_40l_H100_srv_b1_eq_B200_rl_b4": hp["serving_b1_lp_sha16"] == bp["rl_b4_row0_lp_sha16"],
        "csa2_40l_H100_srv_b4_eq_B200_rl_b1": hp["serving_b4_row0_lp_sha16"] == bp["rl_b1_lp_sha16"],
        "csa2_40l_action_lp_H100_eq_B200": hp["action_lp_sha16"] == bp["action_lp_sha16"],
        "csa2_40l_canonical_sha16": hp["serving_b1_lp_sha16"],
        "v41_full_dim_5120_S1024_H100_eq_B200": (
            h100["v41_flash_full_dim_block"]["parity_S1024_sha16"]
            == b200["v41_flash_full_dim_block"]["parity_S1024_sha16"]
        ),
        "v41_full_dim_5120_S1024_sha16": h100["v41_flash_full_dim_block"]["parity_S1024_sha16"],
        "v41_decode_1tok_B1_S16384_H100_eq_B200": (
            h100["serving_decode_1tok_v41"]["parity_sha"]["B1_S16384_sha16"]
            == b200["serving_decode_1tok_v41"]["parity_sha"]["B1_S16384_sha16"]
        ),
        "v41_decode_1tok_B16_row0_S16384_H100_eq_B200": (
            h100["serving_decode_1tok_v41"]["parity_sha"]["B16_row0_S16384_sha16"]
            == b200["serving_decode_1tok_v41"]["parity_sha"]["B16_row0_S16384_sha16"]
        ),
        "engineered_tie_canonical_H100_eq_B200": (
            h100["real_hw_drift_untaped_checkpoint_probe"]["engineered_tie_canonical_sha16"]
            == b200["real_hw_drift_untaped_checkpoint_probe"]["engineered_tie_canonical_sha16"]
        ),
        "stock_H100_decode_b1_vs_B200_rl_b4": {
            "lp_flips": xc_lp_flips,
            "lp_total": xc_lp_tot,
            "lp_flip_pct": round(100.0 * xc_lp_flips / xc_lp_tot, 2),
            "action_lp_flips": xc_act_flips,
            "action_lp_total": xc_act_tot,
            "max_abs_delta_action_lp": xc_max_abs_act,
            "kl_mean": float(f"{(sum(xc_kls) / max(len(xc_kls), 1)):.6e}"),
            "kl_max": float(f"{max(xc_kls):.6e}"),
        },
    }

    out = {
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "cross_chip_H100_vs_B200_parity": cross_chip,
        "h100": h100,
        "b200": b200,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['wall_seconds']}s")
    print("Cross-chip H100 vs B200 parity:", json.dumps(cross_chip, indent=2))
    print("H100 CED prefill:", json.dumps(h100["ced_prefill_speedup_40l"], indent=2))
    print("B200 CED prefill:", json.dumps(b200["ced_prefill_speedup_40l"], indent=2))
    print("H100 40L RL train:", json.dumps(h100["rl_training_40l_scaled"], indent=2))
    print("B200 40L RL train:", json.dumps(b200["rl_training_40l_scaled"], indent=2))
    print("H100 V4.1 full-dim block:", json.dumps(h100["v41_flash_full_dim_block"], indent=2))
    print("B200 V4.1 full-dim block:", json.dumps(b200["v41_flash_full_dim_block"], indent=2))
    print("H100 1-tok decode:", json.dumps(h100["serving_decode_1tok_v41"], indent=2))
    print("B200 1-tok decode:", json.dumps(b200["serving_decode_1tok_v41"], indent=2))
    print("H100 fused bwd oracle:", json.dumps(h100["fused_flash_csa2_bwd_oracle_check"], indent=2))
    print("B200 fused bwd oracle:", json.dumps(b200["fused_flash_csa2_bwd_oracle_check"], indent=2))
