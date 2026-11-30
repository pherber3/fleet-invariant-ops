"""Quick standalone Modal probes:
1. 10-step steady-state CUDAGraph TP=2 decode on 2x H100 (Qwen3-8B, B=64, N_gen=128):
   Stock CUDAGraph vs. Fixed-Tiles (TML batch_invariant_ops) CUDAGraph vs. Fleet-Invariant CUDAGraph.
2. FP8 (float8_e4m3fn) 32-element MMA silicon-atom probe on 1x H100 (sm_90) vs. 1x B200 (sm_100a):
   Tests permutation invariance inside K=32 and compares exact fp32 output bits (Hopper 13-bit truncation vs Blackwell).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "fio-probe-tml-cg-and-fp8"
app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("fio-hf-model-cache")

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = str(REPO_ROOT / "src")
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_tml_cudagraph_and_fp8.json"

MODEL_ID = "Qwen/Qwen3-8B"
B_ROLL = 64
L_PREF = 112
N_GEN = 128
MAX_SEQ_LEN = 256

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.11.0",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .add_local_dir(REPO_SRC, remote_path="/root/fio_src")
)


def _fp8_atom_probe_impl() -> dict[str, Any]:
    import numpy as np
    import torch
    import triton
    import triton.language as tl

    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)

    @triton.jit
    def fp8_dot_k32_kernel(a_ptr, b_ptr, c_ptr):
        # 64x32 @ 32x64 so Hopper emits wgmma and Blackwell emits tcgen05 (not 16x8x32 mma.sync)
        rm = tl.arange(0, 64)[:, None]
        rk = tl.arange(0, 32)[None, :]
        rn = tl.arange(0, 64)[None, :]
        a = tl.load(a_ptr + rm * 32 + rk)
        b = tl.load(b_ptr + tl.arange(0, 32)[:, None] * 64 + rn)
        acc = tl.dot(a, b, out_dtype=tl.float32)
        tl.store(c_ptr + rm * 64 + rn, acc)

    def run_triton_fp8(a_f32: np.ndarray, b_f32: np.ndarray) -> tuple[float, int]:
        a_t = torch.from_numpy(a_f32).to(dev).to(torch.float8_e4m3fn).contiguous()
        b_t = torch.from_numpy(b_f32).to(dev).to(torch.float8_e4m3fn).contiguous()
        c_t = torch.zeros((64, 64), device=dev, dtype=torch.float32)
        fp8_dot_k32_kernel[(1,)](a_t, b_t, c_t, num_warps=4)
        torch.cuda.synchronize(dev)
        val = float(c_t[0, 0].item())
        bits = int(c_t[0, 0].view(torch.int32).item()) & 0xFFFFFFFF
        return val, bits

    def run_cublas_scaled_mm(a_f32: np.ndarray, b_f32: np.ndarray) -> tuple[float, int]:
        a_t = torch.from_numpy(a_f32).to(dev).to(torch.float8_e4m3fn).contiguous()
        b_col = torch.from_numpy(b_f32.T.copy()).to(dev).to(torch.float8_e4m3fn).t()
        s = torch.ones((1,), device=dev, dtype=torch.float32)
        out = torch._scaled_mm(a_t, b_col, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        val = float(out[0, 0].float().item())
        bits = int(out[0, 0].view(torch.uint16).item()) & 0xFFFF
        return val, bits

    # 1. Permutation invariance test inside K=32 with large + small cancellation
    rng = np.random.default_rng(12345)
    base_a = np.zeros((64, 32), dtype=np.float32)
    base_b = np.ones((32, 64), dtype=np.float32)
    vec = np.array(
        [448.0, -448.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125] + [0.0625] * 24,
        dtype=np.float32,
    )
    base_a[0, :] = vec
    exact_sum = float(np.sum(vec.astype(np.float64)))

    perm_vals = []
    perm_bits = []
    for p_idx in range(16):
        perm = np.arange(32) if p_idx == 0 else rng.permutation(32)
        v, b = run_triton_fp8(base_a[:, perm], base_b[perm, :])
        perm_vals.append(v)
        perm_bits.append(f"0x{b:08x}")

    # 2. Fractional bit-width sweep: [+448, -448, 2^-k, 0, ...] with B = [448, 448, 1, ...]
    # Large products = +/- 448^2 = +/- 200,704 (~2^17.6); small product = 2^-k.
    # Exposes 13-bit (Hopper wgmma) vs ~22-25 bit (Blackwell tcgen05) fractional accumulation!
    trunc_sweep = []
    for k in range(10):
        a_m = np.zeros((64, 32), dtype=np.float32)
        b_m = np.ones((32, 64), dtype=np.float32)
        small = float(2.0 ** (-k))
        a_m[0, 0] = 448.0
        a_m[0, 1] = -448.0
        a_m[0, 2] = small
        b_m[0, 0] = 448.0
        b_m[1, 0] = 448.0
        b_m[2, 0] = 1.0
        tv, tb = run_triton_fp8(a_m, b_m)
        cv, cb = run_cublas_scaled_mm(a_m, b_m)
        trunc_sweep.append({
            "k": k,
            "small": small,
            "triton_val": tv,
            "triton_u32": f"0x{tb:08x}",
            "scaled_mm_bf16_val": cv,
            "scaled_mm_u16": f"0x{cb:04x}",
        })

    return {
        "device_name": name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "exact_fp64_sum": exact_sum,
        "perm_num_distinct_u32": len(set(perm_bits)),
        "perm_first_val": perm_vals[0],
        "perm_first_u32": perm_bits[0],
        "perm_all_u32": perm_bits,
        "truncation_sweep": trunc_sweep,
    }


@app.function(image=image, gpu="H100", timeout=300)
def probe_fp8_h100() -> dict[str, Any]:
    return _fp8_atom_probe_impl()


@app.function(image=image, gpu="B200", timeout=300)
def probe_fp8_b200() -> dict[str, Any]:
    return _fp8_atom_probe_impl()


def _tp2_cudagraph_worker(rank: int, world_size: int, lib_path_str: str, ret_dict: Any) -> None:
    import gc

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, "/root/fio_src")
    tml_dir = Path("/tmp/tml_repo")
    if rank == 0 and not (tml_dir / "batch_invariant_ops").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/thinking-machines-lab/batch_invariant_ops.git", str(tml_dir)],
            check=True,
        )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29541"
    os.environ["HF_HOME"] = "/hf-cache"
    os.environ["HF_HUB_CACHE"] = "/hf-cache"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    dist.barrier()
    sys.path.insert(0, str(tml_dir))

    import batch_invariant_ops as tml_bi

    from fleet_invariant_ops.collectives.cudagraph_tp_decode import CUDAGraphTPQwen3Engine
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import NVLinkOneShotButterfly

    dev = torch.device(f"cuda:{rank}")
    oneshot = NVLinkOneShotButterfly(rank=rank, tp_size=world_size, lib_path=Path(lib_path_str))
    assert oneshot.p2p_ready, f"Rank {rank}: NVLinkOneShotButterfly P2P not ready!"

    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        cache_dir="/hf-cache",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    engine = CUDAGraphTPQwen3Engine.from_hf_model(
        hf_model,
        tp_size=world_size,
        rank=rank,
        oneshot=oneshot,
        device=dev,
        dtype=torch.bfloat16,
        max_batch_size=B_ROLL,
        max_seq_len=MAX_SEQ_LEN,
        n_slabs_col=4,
        n_slabs_mlp=2,
        n_slabs_row=16,
        lora_mode="unmerged_exact",
        lora_rank=16,
        lora_alpha=32.0,
        lora_layers=tuple(range(24, 36)),
        lora_target_modules=("q_proj", "v_proj", "o_proj", "down_proj"),
    )
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()
    engine.reset_lora_weights_inplace()

    def step_fn(in_ids, pos_ids, k_cache, v_cache):
        B, T = in_ids.shape
        x = F.embedding(in_ids, engine.embed_weight)
        pos_b = pos_ids.long()
        cos = engine.cos_table[pos_b]
        sin = engine.sin_table[pos_b]
        half_d = engine.head_dim // 2
        k_arange = torch.arange(engine.max_seq_len, device=x.device, dtype=torch.int32)[None, :]
        attn_mask = (k_arange <= pos_ids[:, None])[:, None, None, :]
        b_idx = torch.arange(B, device=x.device, dtype=torch.long)

        for l_idx in range(engine.n_layers):
            h = F.rms_norm(x, (engine.hidden_size,), engine.in_norms[l_idx], engine.rms_norm_eps)
            qkv = F.linear(h, engine.w_qkv[l_idx])
            q = qkv[:, :, : engine.q_dim_local].view(B, T, engine.n_heads_local, engine.head_dim)
            k = qkv[:, :, engine.q_dim_local : engine.q_dim_local + engine.kv_dim_local].view(B, T, engine.n_kv_heads_local, engine.head_dim)
            v = qkv[:, :, engine.q_dim_local + engine.kv_dim_local :].view(B, T, engine.n_kv_heads_local, engine.head_dim)
            if engine.q_norms[l_idx] is not None:
                q = F.rms_norm(q, (engine.head_dim,), engine.q_norms[l_idx], engine.rms_norm_eps)
                k = F.rms_norm(k, (engine.head_dim,), engine.k_norms[l_idx], engine.rms_norm_eps)
            c = cos[:, None, None, :]
            s = sin[:, None, None, :]
            q = torch.cat([q[..., :half_d] * c - q[..., half_d:] * s, q[..., half_d:] * c + q[..., :half_d] * s], dim=-1)
            k = torch.cat([k[..., :half_d] * c - k[..., half_d:] * s, k[..., half_d:] * c + k[..., :half_d] * s], dim=-1)
            k_cache[l_idx, b_idx, :, pos_b, :] = k[:, 0, :, :]
            v_cache[l_idx, b_idx, :, pos_b, :] = v[:, 0, :, :]
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2), k_cache[l_idx, :B], v_cache[l_idx, :B], attn_mask=attn_mask, enable_gqa=(engine.gqa_ratio > 1)
            )
            o_out = F.linear(attn.transpose(1, 2).reshape(B, T, engine.q_dim_local), engine.w_o[l_idx])
            dist.all_reduce(o_out, op=dist.ReduceOp.SUM)
            x = x + o_out
            h2 = F.rms_norm(x, (engine.hidden_size,), engine.post_norms[l_idx], engine.rms_norm_eps)
            gu = F.linear(h2, engine.w_gate_up[l_idx])
            act = F.silu(gu[:, :, : engine.i_local]) * gu[:, :, engine.i_local :]
            d_out = F.linear(act, engine.w_down[l_idx])
            dist.all_reduce(d_out, op=dist.ReduceOp.SUM)
            x = x + d_out

        h_f = F.rms_norm(x, (engine.hidden_size,), engine.final_norm_weight, engine.rms_norm_eps)
        logits = F.linear(h_f, engine.lm_head_weight)
        return F.log_softmax(logits[:, 0, :].float(), dim=-1)

    k_cache, v_cache = engine.ensure_kv_cache(B_ROLL)
    in_buf = torch.randint(10, 1000, (B_ROLL, 1), dtype=torch.long, device=dev)
    pos_buf = torch.full((B_ROLL,), L_PREF - 1, dtype=torch.int32, device=dev)

    def bench_mode(label: str, use_tml: bool) -> dict[str, Any]:
        ctx = tml_bi.set_batch_invariant_mode(True) if use_tml else torch.no_grad()
        try:
            with torch.no_grad(), ctx:
                cap_stream = torch.cuda.Stream(device=dev)
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(cap_stream):
                    for _ in range(3):
                        _ = step_fn(in_buf, pos_buf, k_cache, v_cache)
                torch.cuda.current_stream(dev).wait_stream(cap_stream)
                torch.cuda.synchronize(dev)
                dist.barrier()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_stream):
                    _ = step_fn(in_buf, pos_buf, k_cache, v_cache)
                torch.cuda.synchronize(dev)
                dist.barrier()

                dec_times = []
                for _step_i in range(11):
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    for tok_i in range(N_GEN):
                        pos_buf.fill_(L_PREF - 1 + tok_i)
                        g.replay()
                    torch.cuda.synchronize(dev)
                    dec_times.append((time.perf_counter() - t0) * 1e3)
                steady = dec_times[1:]
                return {
                    "label": label,
                    "cudagraph_captured": True,
                    "mean_decode_128_ms": round(statistics.mean(steady), 3),
                    "mean_decode_ms_per_tok": round(statistics.mean(steady) / N_GEN, 3),
                    "all_steps_ms": [round(x, 2) for x in dec_times],
                }
        except Exception as exc:
            return {
                "label": label,
                "cudagraph_captured": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    stock_res = bench_mode("stock_cudagraph_tp2", use_tml=False)
    tml_res = bench_mode("tml_cudagraph_tp2", use_tml=True)

    # Also measure ours CUDAGraph decode_128 on the exact same container
    engine.capture_decode_graph(batch_size=B_ROLL, return_log_probs=True, warmup_steps=3)
    torch.cuda.synchronize(dev)
    dist.barrier()
    zero_kv_start = torch.zeros((B_ROLL,), dtype=torch.int32, device=dev)
    engine._static_kv_start.copy_(zero_kv_start)
    pos_table = [torch.full((B_ROLL,), L_PREF - 1 + s, dtype=torch.int32, device=dev) for s in range(N_GEN)]
    with torch.no_grad():
        ours_times = []
        for _step_i in range(11):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for tok_i in range(N_GEN):
                engine._static_input_ids.copy_(in_buf)
                engine._static_pos_ids.copy_(pos_table[tok_i])
                engine._decode_graph.replay()
            torch.cuda.synchronize(dev)
            ours_times.append((time.perf_counter() - t0) * 1e3)
    steady_ours = ours_times[1:]
    ours_res = {
        "label": "ours_cudagraph_tp2",
        "cudagraph_captured": True,
        "mean_decode_128_ms": round(statistics.mean(steady_ours), 3),
        "mean_decode_ms_per_tok": round(statistics.mean(steady_ours) / N_GEN, 3),
        "all_steps_ms": [round(x, 2) for x in ours_times],
    }

    if rank == 0:
        ret_dict["device"] = torch.cuda.get_device_name(0)
        ret_dict["stock"] = stock_res
        ret_dict["tml"] = tml_res
        ret_dict["ours"] = ours_res
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:2", volumes={"/hf-cache": hf_vol}, timeout=600)
def probe_tml_cudagraph_tp2() -> dict[str, Any]:
    import torch.multiprocessing as mp

    sys.path.insert(0, "/root/fio_src")
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import compile_oneshot_library

    lib_path_str = str(compile_oneshot_library())
    mgr = mp.Manager()
    ret = mgr.dict()
    mp.spawn(_tp2_cudagraph_worker, args=(2, lib_path_str, ret), nprocs=2, join=True)
    return dict(ret)


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    print("Launching 3 Modal probes in parallel: FP8 H100, FP8 B200, and 2x H100 TML CUDAGraph TP=2...")
    f_h100 = probe_fp8_h100.spawn()
    f_b200 = probe_fp8_b200.spawn()
    f_tp2 = probe_tml_cudagraph_tp2.spawn()

    res_h100 = f_h100.get()
    res_b200 = f_b200.get()
    res_tp2 = f_tp2.get()

    # Cross-chip comparison for FP8
    fp8_matches = [
        (h["k"], h["triton_u32"] == b["triton_u32"], h["triton_val"], b["triton_val"])
        for h, b in zip(res_h100["truncation_sweep"], res_b200["truncation_sweep"], strict=True)
    ]
    out = {
        "fp8_h100": res_h100,
        "fp8_b200": res_b200,
        "fp8_cross_chip_match_count": sum(1 for _, m, _, _ in fp8_matches if m),
        "fp8_cross_chip_total": len(fp8_matches),
        "fp8_comparison": [
            {"k": k, "match": m, "h100_val": hv, "b200_val": bv} for k, m, hv, bv in fp8_matches
        ],
        "tp2_cudagraph_10step": res_tp2,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved to {OUT_JSON}")
