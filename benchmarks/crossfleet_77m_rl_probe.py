"""
Final Post-/simplify Cross-Fleet 77.8M Logprob RL Audit (`2x H100 TP=2 CUDAGraph`
-> `1x B200 TP=1 Batched Prefill`) on `Qwen/Qwen3-8B` (`B = 8`, `64` new tokens =
`512` trajectory tokens x `151,936` vocab = `77,791,232` FP32 & BF16 logprobs).

Runs sequentially (`2x H100` first, then `1x B200`) to keep peak GPU usage <= 2 GPUs.
Refreshes the `ours` (`CUDAGraphTPQwen3Engine`) hashes, parity, and latency from
post-`/simplify` `HEAD`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "fio-final-crossfleet-77m-rl"
app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("fio-hf-model-cache")

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = str(REPO_ROOT / "src")
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "qwen3_8b_serving_and_rl_results.json"
TMP_AUDIT_VOL_PATH = "/hf-cache/.tmp_final_qwen3_77m_audit.pt"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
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

PROMPTS_8 = [
    "Solve step by step and put the final integer inside \\boxed{}: What is 37 * 24 + 19?",
    "Solve step by step and put the final integer inside \\boxed{}: A train travels 180 km in 3 hours. How far does it travel in 7 hours?",
    "Solve step by step and put the final integer inside \\boxed{}: If 5x - 12 = 38, what is x?",
    "Solve step by step and put the final integer inside \\boxed{}: A store has 144 apples packed equally into 12 boxes. How many apples are in 5 boxes?",
    "Solve step by step and put the final integer inside \\boxed{}: What is the sum of all integers from 1 to 25?",
    "Solve step by step and put the final integer inside \\boxed{}: A rectangle has perimeter 64 and length 20. What is its area?",
    "Solve step by step and put the final integer inside \\boxed{}: Compute 2^10 - 3^5.",
    "Solve step by step and put the final integer inside \\boxed{}: If 4 notebooks cost $18, how much do 10 notebooks cost?",
]


def _tp2_worker(rank: int, world_size: int, lib_path_str: str, res_q) -> None:
    sys.path.insert(0, "/root/fio_src")
    os.environ["HF_HOME"] = "/hf-cache"
    os.environ["HF_HUB_CACHE"] = "/hf-cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from fleet_invariant_ops.collectives.cudagraph_tp_decode import CUDAGraphTPQwen3Engine
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import NVLinkOneShotButterfly

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:29527",
        world_size=world_size,
        rank=rank,
    )

    oneshot = NVLinkOneShotButterfly(rank=rank, tp_size=world_size, lib_path=Path(lib_path_str))
    assert oneshot.p2p_ready, f"Rank {rank}: NVLinkOneShotButterfly P2P not ready!"

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir="/hf-cache", local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    hf_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B",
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
        max_batch_size=8,
        max_seq_len=256,
        n_slabs_col=4,
        n_slabs_mlp=2,
        n_slabs_row=16,
    )
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    B = 8
    max_new = 64
    enc = tok(PROMPTS_8, return_tensors="pt", padding=True, truncation=True, max_length=128)
    prompt_ids = enc["input_ids"].to(dev)
    attn_mask = enc["attention_mask"].to(dev)
    L_p = int(prompt_ids.shape[1])

    t_cap0 = time.perf_counter()
    engine.capture_decode_graph(batch_size=B, return_log_probs=True, warmup_steps=3)
    torch.cuda.synchronize(dev)
    cap_s = time.perf_counter() - t_cap0

    # Warm prefill once
    if L_p > 1:
        engine.prefill_kv_cache(prompt_ids[:, :-1], attention_mask=attn_mask[:, :-1], compute_logits=False)
    torch.cuda.synchronize(dev)

    # Timed prefill + 64-step CUDAGraph decode collecting ALL 512 x 151,936 FP32 & BF16 logprobs
    t_pref0 = time.perf_counter()
    if L_p > 1:
        engine.prefill_kv_cache(prompt_ids[:, :-1], attention_mask=attn_mask[:, :-1], compute_logits=False)
    torch.cuda.synchronize(dev)
    prefill_ms = (time.perf_counter() - t_pref0) * 1e3

    kv_start = CUDAGraphTPQwen3Engine._kv_start_from_attention_mask(attn_mask, B, dev)
    cur_tok = prompt_ids[:, -1].contiguous()
    pos_t = torch.full((B,), L_p - 1, dtype=torch.int32, device=dev)

    gen_ids_steps = []
    argmax_steps = []
    chosen_lps_steps = []
    slice_row0_fp32 = []
    h_fp32 = hashlib.sha256()
    h_bf16 = hashlib.sha256()

    # Run pure timed decode first (no CPU copies inside timing window!)
    t_dec0 = time.perf_counter()
    cur_t_bench = cur_tok.clone()
    pos_bench = pos_t.clone()
    for _step in range(max_new):
        lps = engine.decode_step_captured(cur_t_bench, pos_bench, kv_start)
        cur_t_bench = lps.argmax(dim=-1)
        pos_bench = pos_bench + 1
    torch.cuda.synchronize(dev)
    decode_64_ms = (time.perf_counter() - t_dec0) * 1e3

    # Now re-run deterministic rollout to hash all 77,791,232 FP32 & BF16 logprobs cleanly
    if L_p > 1:
        engine.prefill_kv_cache(prompt_ids[:, :-1], attention_mask=attn_mask[:, :-1], compute_logits=False)
    torch.cuda.synchronize(dev)
    cur_tok = prompt_ids[:, -1].contiguous()
    pos_t = torch.full((B,), L_p - 1, dtype=torch.int32, device=dev)
    for _step in range(max_new):
        lps = engine.decode_step_captured(cur_tok, pos_t, kv_start)  # [B, V] fp32
        nxt = lps.argmax(dim=-1)
        if rank == 0:
            lps_cpu = lps.detach().cpu().contiguous()
            h_fp32.update(lps_cpu.view(torch.uint32).numpy().tobytes())
            h_bf16.update(lps_cpu.to(torch.bfloat16).view(torch.uint16).numpy().tobytes())
            nxt_cpu = nxt.detach().cpu()
            gen_ids_steps.append(nxt_cpu)
            argmax_steps.append(nxt_cpu)
            chosen_lps_steps.append(lps_cpu.gather(-1, nxt_cpu.unsqueeze(-1)).squeeze(-1))
            slice_row0_fp32.append(lps_cpu[0])
        cur_tok = nxt
        pos_t = pos_t + 1

    if rank == 0:
        gen_ids = torch.stack(gen_ids_steps, dim=1)  # [B, 64]
        full_ids = torch.cat([prompt_ids.cpu(), gen_ids], dim=1)  # [B, L_p + 64]
        chosen_lps = torch.stack(chosen_lps_steps, dim=1)  # [B, 64]
        argmax_ids = torch.stack(argmax_steps, dim=1)  # [B, 64]
        slice_64 = torch.stack(slice_row0_fp32, dim=0)  # [64, V]
        payload = {
            "gpu_name": torch.cuda.get_device_name(dev),
            "prompt_len": L_p,
            "batch_size": B,
            "max_new": max_new,
            "vocab_size": int(slice_64.shape[-1]),
            "capture_s": round(cap_s, 3),
            "prefill_ms": round(prefill_ms, 3),
            "decode_64_ms": round(decode_64_ms, 3),
            "decode_ms_per_tok": round(decode_64_ms / max_new, 3),
            "full_ids": full_ids,
            "attn_mask": attn_mask.cpu(),
            "gen_ids": gen_ids,
            "chosen_lps": chosen_lps,
            "argmax_ids": argmax_ids,
            "slice_64_fp32": slice_64,
            "h100_tp2_full_fp32_sha256": h_fp32.hexdigest(),
            "h100_tp2_full_bf16_sha256": h_bf16.hexdigest(),
        }
        torch.save(payload, TMP_AUDIT_VOL_PATH)
        res_q.put({
            "gpu_name": payload["gpu_name"],
            "capture_s": payload["capture_s"],
            "prefill_ms": payload["prefill_ms"],
            "decode_64_ms": payload["decode_64_ms"],
            "decode_ms_per_tok": payload["decode_ms_per_tok"],
            "h100_tp2_full_fp32_sha256": payload["h100_tp2_full_fp32_sha256"],
            "h100_tp2_full_bf16_sha256": payload["h100_tp2_full_bf16_sha256"],
        })

    oneshot.close()
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:2", volumes={"/hf-cache": hf_vol}, timeout=900)
def run_h100_tp2_rollout() -> dict[str, Any]:
    import multiprocessing as mp

    sys.path.insert(0, "/root/fio_src")
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import compile_oneshot_library

    lib_path = compile_oneshot_library()
    ctx = mp.get_context("spawn")
    res_q = ctx.Queue()
    procs = [ctx.Process(target=_tp2_worker, args=(r, 2, str(lib_path), res_q)) for r in range(2)]
    for p in procs:
        p.start()
    meta = res_q.get(timeout=600)
    for p in procs:
        p.join(timeout=60)
        if p.exitcode != 0:
            raise RuntimeError(f"TP=2 worker exited with code {p.exitcode}")
    hf_vol.commit()
    print("[2x H100 TP=2] rollout meta:", json.dumps(meta, indent=2), flush=True)
    return meta


@app.function(image=image, gpu="B200", volumes={"/hf-cache": hf_vol}, timeout=900)
def run_b200_tp1_verify() -> dict[str, Any]:
    sys.path.insert(0, "/root/fio_src")
    os.environ["HF_HOME"] = "/hf-cache"
    os.environ["HF_HUB_CACHE"] = "/hf-cache"
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    from transformers import AutoModelForCausalLM

    from fleet_invariant_ops.collectives.cudagraph_tp_decode import CUDAGraphTPQwen3Engine

    hf_vol.reload()
    try:
        payload = torch.load(TMP_AUDIT_VOL_PATH, map_location="cpu", weights_only=False)
        dev = torch.device("cuda:0")
        hf_model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-8B",
            dtype=torch.bfloat16,
            cache_dir="/hf-cache",
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        engine = CUDAGraphTPQwen3Engine.from_hf_model(
            hf_model,
            tp_size=1,
            rank=0,
            device=dev,
            dtype=torch.bfloat16,
            max_batch_size=8,
            max_seq_len=256,
            n_slabs_col=4,
            n_slabs_mlp=2,
            n_slabs_row=16,
        )
        del hf_model
        gc.collect()
        torch.cuda.empty_cache()

        B = int(payload["batch_size"])
        L_p = int(payload["prompt_len"])
        max_new = int(payload["max_new"])
        vocab = int(payload["vocab_size"])
        full_ids = payload["full_ids"].to(dev)
        attn_mask = payload["attn_mask"].to(dev)
        full_mask = torch.cat([attn_mask, torch.ones((B, max_new), dtype=attn_mask.dtype, device=dev)], dim=1)

        with torch.no_grad():
            # Warmup once
            _ = engine.forward_prefill_tp1(
                full_ids,
                attention_mask=full_mask,
                return_log_probs=True,
                logit_slice=slice(L_p - 1, L_p - 1 + max_new),
            )
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            b200_lps = engine.forward_prefill_tp1(
                full_ids,
                attention_mask=full_mask,
                return_log_probs=True,
                logit_slice=slice(L_p - 1, L_p - 1 + max_new),
            )  # [B, max_new, vocab] fp32
            torch.cuda.synchronize(dev)
            b200_prefill_ms = (time.perf_counter() - t0) * 1e3

        b200_cpu = b200_lps.detach().cpu().contiguous()  # [B, 64, V]
        h_fp32 = hashlib.sha256()
        h_bf16 = hashlib.sha256()
        for step in range(max_new):
            step_mat = b200_cpu[:, step, :].contiguous()  # [B, V] matching H100 step order
            h_fp32.update(step_mat.view(torch.uint32).numpy().tobytes())
            h_bf16.update(step_mat.to(torch.bfloat16).view(torch.uint16).numpy().tobytes())

        gen_ids = payload["gen_ids"]
        b200_chosen = b200_cpu.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)  # [B, 64]
        b200_argmax = b200_cpu.argmax(dim=-1)  # [B, 64]
        b200_slice_64 = b200_cpu[0]  # [64, V]

        s_chosen = payload["chosen_lps"]
        s_slice = payload["slice_64_fp32"]
        chosen_flips = int((s_chosen.view(torch.uint32) != b200_chosen.view(torch.uint32)).sum().item())
        argmax_mismatches = int((payload["argmax_ids"] != b200_argmax).sum().item())
        slice_fp32_flips = int((s_slice.view(torch.uint32) != b200_slice_64.view(torch.uint32)).sum().item())
        slice_bf16_flips = int(
            (s_slice.to(torch.bfloat16).view(torch.uint16) != b200_slice_64.to(torch.bfloat16).view(torch.uint16)).sum().item()
        )

        diff_chosen = b200_chosen - s_chosen
        is_ratio = torch.exp(diff_chosen)
        if chosen_flips == 0 and slice_fp32_flips == 0:
            mean_kl = 0.0
            max_kl = 0.0
            max_abs_delta = 0.0
            min_is = 1.0
            max_is = 1.0
            max_abs_is_err = 0.0
        else:
            kl_per_step = (torch.exp(s_slice) * (s_slice - b200_slice_64)).sum(dim=-1)
            mean_kl = float(kl_per_step.mean().item())
            max_kl = float(kl_per_step.max().item())
            max_abs_delta = float(diff_chosen.abs().max().item())
            min_is = float(is_ratio.min().item())
            max_is = float(is_ratio.max().item())
            max_abs_is_err = float((is_ratio - 1.0).abs().max().item())

        b200_fp32_sha = h_fp32.hexdigest()
        b200_bf16_sha = h_bf16.hexdigest()

        res = {
            "rollout_sampler": "2x NVIDIA H100 (sm_90, TP=2, B=8 CUDAGraph decode)",
            "prefill_trainer": "1x NVIDIA B200 (sm_100a, TP=1, batched prefill)",
            "total_trajectory_tokens": B * max_new,
            "vocab_size": vocab,
            "total_logprobs_hashed": B * max_new * vocab,
            "full_77M_fp32_sha256_identical": payload["h100_tp2_full_fp32_sha256"] == b200_fp32_sha,
            "full_77M_bf16_sha256_identical": payload["h100_tp2_full_bf16_sha256"] == b200_bf16_sha,
            "h100_tp2_full_fp32_sha256": payload["h100_tp2_full_fp32_sha256"],
            "b200_tp1_full_fp32_sha256": b200_fp32_sha,
            "h100_tp2_full_bf16_sha256": payload["h100_tp2_full_bf16_sha256"],
            "b200_tp1_full_bf16_sha256": b200_bf16_sha,
            "chosen_token_fp32_bit_flips": chosen_flips,
            "argmax_token_mismatches": argmax_mismatches,
            "slice_64x151936_fp32_bit_flips": slice_fp32_flips,
            "slice_64x151936_bf16_bit_flips": slice_bf16_flips,
            "slice_total_elements": max_new * vocab,
            "mean_kl_sampler_trainer": mean_kl,
            "max_kl_sampler_trainer": max_kl,
            "max_abs_delta_chosen_logprob": max_abs_delta,
            "min_is_ratio": min_is,
            "max_is_ratio": max_is,
            "max_abs_is_ratio_err": max_abs_is_err,
            "cudagraph_tp2_capture_s": payload["capture_s"],
            "h100_tp2_prefill_ms": payload["prefill_ms"],
            "h100_tp2_decode_64_ms": payload["decode_64_ms"],
            "h100_tp2_decode_ms_per_tok": payload["decode_ms_per_tok"],
            "b200_tp1_prefill_ms": round(b200_prefill_ms, 3),
        }
        print("[1x B200 TP=1] audit result:", json.dumps(res, indent=2), flush=True)
        return res
    finally:
        if os.path.exists(TMP_AUDIT_VOL_PATH):
            os.remove(TMP_AUDIT_VOL_PATH)
            hf_vol.commit()


@app.local_entrypoint()
def main() -> None:
    print("Running 77.8M cross-fleet RL audit sequentially: 2x H100 TP=2 -> 1x B200 TP=1...")
    _ = run_h100_tp2_rollout.remote()
    res = run_b200_tp1_verify.remote()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    existing.setdefault("crossfleet_rl_h100_tp2_to_b200_tp1", {})["ours"] = res
    OUT_JSON.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Updated crossfleet_rl_h100_tp2_to_b200_tp1['ours'] -> {OUT_JSON}")
