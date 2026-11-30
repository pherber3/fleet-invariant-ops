"""
Final Post-/simplify Modal H100 -> B200 (1 GPU at a time!) Benchmark Driver
for Deliverable 1: `modern_2026_inkling_qwen35_results.json`.

Measures ALL THREE stacks (`stock`, `tml`, `ours`) on BOTH `H100` (`sm_90`)
and `B200` (`sm_100a`) for:
  1. `thinkingmachines/Inkling-2-Mini` (48-pass looped 128-expert Top-8 MoE +
     dynamic short conv + attention residuals, V = 200,058)
  2. `Qwen/Qwen3.5-9B` (32-layer 3:1 hybrid Gated DeltaNet + full GQA, V = 248,320)
  3. Cross-fleet `H100 T=1 recurrent decode -> B200 single-pass prefill`
     63.6M FP32 logprob RL audit (256 tokens x 248,320 vocab) for all 3 stacks.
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

APP_NAME = "fio-final-inkling-qwen35"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("fio-hf-model-cache")

REPO_LOCAL = Path(__file__).resolve().parents[1]
OUT_JSON_LOCAL = REPO_LOCAL / "benchmarks" / "results" / "modern_2026_inkling_qwen35_results.json"
TMP_AUDIT_VOL_PATH = "/hf-cache/.tmp_final_qwen35_h100_audit.pt"

base_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch",
        "triton",
        "transformers",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "tiktoken",
        "einops",
        "numpy",
    )
    .run_commands(
        "pip install --no-deps 'git+https://github.com/thinking-machines-lab/batch_invariant_ops.git'",
        "pip install --no-deps flash-linear-attention || true",
        "pip install --only-binary=:all: --no-deps causal-conv1d || true",
    )
    .add_local_dir(str(REPO_LOCAL / "src"), "/repo/src")
)

PROMPT_FEYNMAN = "Explain who Richard Feynman was and why path integrals matter in physics."
ALT_PROMPTS_A = [
    "Write a concise proof of the Pythagorean theorem.",
    "Describe how TCP congestion control works.",
    "What causes tides in Earth's oceans?",
    "Summarize the history of the printing press.",
    "Explain how a transformer attention head computes weights.",
    "Compare merge sort and quicksort time complexity.",
    "What is the difference between DNA and RNA?",
]
ALT_PROMPTS_B = [
    "List three differences between granite and basalt.",
    "How does photosynthesis convert sunlight into glucose?",
    "Explain the intuition behind Bayes' theorem.",
    "Describe how a lithium-ion battery stores energy.",
    "What is the role of the Federal Reserve?",
    "How do compilers perform register allocation?",
    "Summarize the plot of Homer's Odyssey in two sentences.",
]


def _sha256_tensor(t) -> str:
    import torch

    tc = t.detach().cpu().contiguous()
    if tc.dtype in (torch.bfloat16, torch.float16):
        raw = tc.view(torch.uint16).numpy().tobytes()
    elif tc.dtype == torch.float32:
        raw = tc.view(torch.uint32).numpy().tobytes()
    else:
        raw = tc.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _detect_wheel_state() -> dict[str, Any]:
    import importlib.metadata as im

    def _ver(pkg: str) -> str | None:
        try:
            return im.version(pkg)
        except Exception:
            return None

    def _importable(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    return {
        "torch": _ver("torch"),
        "triton": _ver("triton"),
        "transformers": _ver("transformers"),
        "batch_invariant_ops": _ver("batch-invariant-ops") or ("installed" if _importable("batch_invariant_ops") else None),
        "flash_linear_attention_version": _ver("flash-linear-attention"),
        "fla_importable": _importable("fla"),
        "causal_conv1d_version": _ver("causal-conv1d"),
        "causal_conv1d_importable": _importable("causal_conv1d"),
    }


def _encode_fixed_len(tokenizer, texts: list[str], target_len: int, dev):
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    rows = []
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=True)
        ids = ids[:target_len] if len(ids) >= target_len else ids + [pad_id] * (target_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long, device=dev)


def _greedy_generate(model, input_ids, max_new: int):
    import torch

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        first_logits = out.logits[:, -1, :].contiguous()
        past = out.past_key_values
        next_tok = first_logits.argmax(dim=-1, keepdim=True)
        gen = [next_tok]
        last_logits = first_logits
        for _ in range(max_new - 1):
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            last_logits = out.logits[:, -1, :].contiguous()
            past = out.past_key_values
            next_tok = last_logits.argmax(dim=-1, keepdim=True)
            gen.append(next_tok)
    return torch.cat(gen, dim=1), first_logits, last_logits


def _eval_inkling_stack(
    tag: str,
    stack: str,
    model,
    tokenizer,
    feynman_ids: list[int],
    dev,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    L_prompt = len(feynman_ids)
    x_b1 = torch.tensor([feynman_ids], dtype=torch.long, device=dev)

    def _make_batch(B: int, co_pool: list[str]):
        texts = [PROMPT_FEYNMAN] + [co_pool[i % len(co_pool)] for i in range(B - 1)]
        return _encode_fixed_len(tokenizer, texts, L_prompt, dev)

    print(f"[{tag}][Inkling-2-Mini][{stack}] Warming up B=1,4,8,16,32...", flush=True)
    for bw in (1, 4, 8, 16):
        _ = _greedy_generate(model, _make_batch(bw, ALT_PROMPTS_A), max_new=3)
    _ = model(input_ids=_make_batch(32, ALT_PROMPTS_A), use_cache=False)
    torch.cuda.synchronize(dev)

    # Solo B=1 reference logits & log_probs
    solo_out = model(input_ids=x_b1, use_cache=False)
    solo_logits = solo_out.logits[0, -1, :].contiguous()
    solo_lp32 = F.log_softmax(solo_logits.float(), dim=-1)
    solo_bf16_u16 = solo_logits.view(torch.uint16).clone()
    solo_lp32_u32 = solo_lp32.view(torch.uint32).clone()

    # Batch invariance & prefill latency across B = 1, 4, 8, 16, 32
    batch_flips_bf16: dict[str, int] = {}
    batch_flips_fp32: dict[str, int] = {}
    prefill_ms_by_B: dict[str, float] = {}
    for B_cur in (1, 4, 8, 16, 32):
        xb = _make_batch(B_cur, ALT_PROMPTS_A)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        ob = model(input_ids=xb, use_cache=False)
        torch.cuda.synchronize(dev)
        dt_ms = (time.perf_counter() - t0) * 1e3
        lg0 = ob.logits[0, -1, :].contiguous()
        lp0 = F.log_softmax(lg0.float(), dim=-1)
        batch_flips_bf16[str(B_cur)] = int((lg0.view(torch.uint16) != solo_bf16_u16).sum().item())
        batch_flips_fp32[str(B_cur)] = int((lp0.view(torch.uint32) != solo_lp32_u32).sum().item())
        prefill_ms_by_B[str(B_cur)] = round(dt_ms, 3)

    # Fixed B=8 co-traffic invariance (pool A vs pool B, prefill + 6-tok decode)
    xb8_a = _make_batch(8, ALT_PROMPTS_A)
    xb8_b = _make_batch(8, ALT_PROMPTS_B)
    gen_a, pref_a, dec_a = _greedy_generate(model, xb8_a, max_new=6)
    gen_b, pref_b, dec_b = _greedy_generate(model, xb8_b, max_new=6)
    cotraffic_prefill_flips = int((pref_a[0].view(torch.uint16) != pref_b[0].view(torch.uint16)).sum().item())
    cotraffic_decode_flips = int((dec_a[0].view(torch.uint16) != dec_b[0].view(torch.uint16)).sum().item())
    cotraffic_gen_match = bool(torch.equal(gen_a[0], gen_b[0]))

    # Warmed serving microbenchmark: B = 1, 4, 8, 16 x 24 tokens (696 total output tokens)
    decode_24tok_s_by_B: dict[str, float] = {}
    gen_feynman_by_B: dict[str, list[int]] = {}
    dec_last_logits_b1_u16 = None
    decode_batch_flips_24tok: dict[str, int] = {}
    total_wall_s = 0.0
    total_out_tokens = 0
    for B_cur in (1, 4, 8, 16):
        xb = _make_batch(B_cur, ALT_PROMPTS_A)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        gen_ids, _, last_lg = _greedy_generate(model, xb, max_new=24)
        torch.cuda.synchronize(dev)
        dt_s = time.perf_counter() - t0
        decode_24tok_s_by_B[f"B{B_cur}_24tok_s"] = round(dt_s, 4)
        gen_feynman_by_B[str(B_cur)] = gen_ids[0].cpu().tolist()
        total_wall_s += dt_s
        total_out_tokens += B_cur * 24
        if B_cur == 1:
            dec_last_logits_b1_u16 = last_lg[0].view(torch.uint16).clone()
            decode_batch_flips_24tok["1"] = 0
        else:
            decode_batch_flips_24tok[str(B_cur)] = int(
                (last_lg[0].view(torch.uint16) != dec_last_logits_b1_u16).sum().item()
            )

    tok_per_s = total_out_tokens / total_wall_s
    unique_completions = len({tuple(v) for v in gen_feynman_by_B.values()})
    sample_text = tokenizer.decode(gen_feynman_by_B["1"], skip_special_tokens=True)

    print(
        f"[{tag}][Inkling-2-Mini][{stack}] wall={total_wall_s:.3f}s ({tok_per_s:.2f} tok/s), "
        f"batch_bf16_flips={sum(batch_flips_bf16.values())}, "
        f"dec24_flips={sum(decode_batch_flips_24tok.values())}, "
        f"cotraf_pref={cotraffic_prefill_flips}, cotraf_dec={cotraffic_decode_flips}",
        flush=True,
    )

    return {
        "solo_logits_bf16_sha256": _sha256_tensor(solo_logits),
        "solo_lp32_sha256": _sha256_tensor(solo_lp32),
        "decode_24tok_last_logits_bf16_sha256": _sha256_tensor(dec_last_logits_b1_u16.view(torch.bfloat16)),
        "generated_token_ids_B1": gen_feynman_by_B["1"],
        "batch_flips_bf16_vs_B1": batch_flips_bf16,
        "batch_flips_fp32_vs_B1": batch_flips_fp32,
        "total_batch_bf16_flips": sum(batch_flips_bf16.values()),
        "decode_24tok_batch_flips_vs_B1": decode_batch_flips_24tok,
        "total_decode_24tok_batch_flips": sum(decode_batch_flips_24tok.values()),
        "fixed_B8_moe_cotraffic_bf16_flips": cotraffic_prefill_flips + cotraffic_decode_flips,
        "fixed_B8_prefill_moe_cotraffic_bf16_flips": cotraffic_prefill_flips,
        "fixed_B8_decode_moe_cotraffic_bf16_flips": cotraffic_decode_flips,
        "fixed_B8_cotraffic_gen_match": cotraffic_gen_match,
        "prefill_forward_ms_by_B": prefill_ms_by_B,
        "decode_24tok_s_by_B": decode_24tok_s_by_B,
        "multi_batch_serve_wall_s": round(total_wall_s, 4),
        "multi_batch_output_tok_per_s": round(tok_per_s, 2),
        "unique_feynman_completions_across_4_regimes": unique_completions,
        "sample_feynman_completion": sample_text,
    }


def _eval_qwen35_stack(
    tag: str,
    stack: str,
    model,
    tokenizer,
    feynman_ids: list[int],
    dev,
    h100_audit_in: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    import torch
    import torch.nn.functional as F

    L_prompt = len(feynman_ids)
    x_b1 = torch.tensor([feynman_ids], dtype=torch.long, device=dev)

    def _make_batch(B: int, co_pool: list[str]):
        texts = [PROMPT_FEYNMAN] + [co_pool[i % len(co_pool)] for i in range(B - 1)]
        return _encode_fixed_len(tokenizer, texts, L_prompt, dev)

    print(f"[{tag}][Qwen3.5-9B][{stack}] Warming up B=1,4,8,16,32...", flush=True)
    for bw in (1, 4, 8, 16):
        _ = _greedy_generate(model, _make_batch(bw, ALT_PROMPTS_A), max_new=3)
    _ = model(input_ids=_make_batch(32, ALT_PROMPTS_A), use_cache=False)
    torch.cuda.synchronize(dev)

    # Solo B=1 reference logits & log_probs
    solo_out = model(input_ids=x_b1, use_cache=False)
    solo_logits = solo_out.logits[0, -1, :].contiguous()
    solo_lp32 = F.log_softmax(solo_logits.float(), dim=-1)
    solo_bf16_u16 = solo_logits.view(torch.uint16).clone()
    solo_lp32_u32 = solo_lp32.view(torch.uint32).clone()

    # Batch invariance & prefill latency across B = 1, 4, 8, 16, 32
    batch_flips_bf16: dict[str, int] = {}
    batch_flips_fp32: dict[str, int] = {}
    prefill_ms_by_B: dict[str, float] = {}
    for B_cur in (1, 4, 8, 16, 32):
        xb = _make_batch(B_cur, ALT_PROMPTS_A)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        ob = model(input_ids=xb, use_cache=False)
        torch.cuda.synchronize(dev)
        dt_ms = (time.perf_counter() - t0) * 1e3
        lg0 = ob.logits[0, -1, :].contiguous()
        lp0 = F.log_softmax(lg0.float(), dim=-1)
        batch_flips_bf16[str(B_cur)] = int((lg0.view(torch.uint16) != solo_bf16_u16).sum().item())
        batch_flips_fp32[str(B_cur)] = int((lp0.view(torch.uint32) != solo_lp32_u32).sum().item())
        prefill_ms_by_B[str(B_cur)] = round(dt_ms, 3)

    # Warmed serving microbenchmark: B = 1, 4, 8, 16 x 32 tokens (928 total output tokens)
    decode_32tok_s_by_B: dict[str, float] = {}
    gen_feynman_by_B: dict[str, list[int]] = {}
    dec_last_logits_b1_u16 = None
    decode_batch_flips_32tok: dict[str, int] = {}
    total_wall_s = 0.0
    total_out_tokens = 0
    for B_cur in (1, 4, 8, 16):
        xb = _make_batch(B_cur, ALT_PROMPTS_A)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        gen_ids, _, last_lg = _greedy_generate(model, xb, max_new=32)
        torch.cuda.synchronize(dev)
        dt_s = time.perf_counter() - t0
        decode_32tok_s_by_B[f"B{B_cur}_32tok_s"] = round(dt_s, 4)
        gen_feynman_by_B[str(B_cur)] = gen_ids[0].cpu().tolist()
        total_wall_s += dt_s
        total_out_tokens += B_cur * 32
        if B_cur == 1:
            dec_last_logits_b1_u16 = last_lg[0].view(torch.uint16).clone()
            decode_batch_flips_32tok["1"] = 0
        else:
            decode_batch_flips_32tok[str(B_cur)] = int(
                (last_lg[0].view(torch.uint16) != dec_last_logits_b1_u16).sum().item()
            )

    tok_per_s = total_out_tokens / total_wall_s
    unique_completions = len({tuple(v) for v in gen_feynman_by_B.values()})
    sample_text = tokenizer.decode(gen_feynman_by_B["1"], skip_special_tokens=True)

    print(
        f"[{tag}][Qwen3.5-9B][{stack}] wall={total_wall_s:.3f}s ({tok_per_s:.2f} tok/s), "
        f"batch_bf16_flips={sum(batch_flips_bf16.values())}, "
        f"dec32_flips={sum(decode_batch_flips_32tok.values())}",
        flush=True,
    )

    stack_res = {
        "solo_logits_bf16_sha256": _sha256_tensor(solo_logits),
        "solo_lp32_sha256": _sha256_tensor(solo_lp32),
        "decode_32tok_last_logits_bf16_sha256": _sha256_tensor(dec_last_logits_b1_u16.view(torch.bfloat16)),
        "generated_token_ids_B1": gen_feynman_by_B["1"],
        "batch_flips_bf16_vs_B1": batch_flips_bf16,
        "batch_flips_fp32_vs_B1": batch_flips_fp32,
        "total_batch_bf16_flips": sum(batch_flips_bf16.values()),
        "decode_32tok_batch_flips_vs_B1": decode_batch_flips_32tok,
        "total_decode_32tok_batch_flips": sum(decode_batch_flips_32tok.values()),
        "prefill_forward_ms_by_B": prefill_ms_by_B,
        "decode_32tok_s_by_B": decode_32tok_s_by_B,
        "multi_batch_serve_wall_s": round(total_wall_s, 4),
        "multi_batch_output_tok_per_s": round(tok_per_s, 2),
        "unique_feynman_completions_across_4_regimes": unique_completions,
        "sample_feynman_completion": sample_text,
    }

    # Cross-fleet 256-token RL logprob audit (256 x 248,320 = 63,569,920 FP32 logprobs)
    audit_payload_or_result: dict[str, Any] | None = None
    N_GEN = 256
    SLICE_STEPS = 32
    if tag == "h100":
        print(f"[h100][Qwen3.5-9B][{stack}] Generating 256-token T=1 recurrent decode RL audit trajectory...", flush=True)
        h_full = hashlib.sha256()
        chosen_lps = []
        argmax_ids = []
        gen_toks = []
        slice_32 = []
        out = model(input_ids=x_b1, use_cache=True)
        past = out.past_key_values
        cur_logits = out.logits[0, -1, :].contiguous()
        for step in range(N_GEN):
            lp = F.log_softmax(cur_logits.float(), dim=-1)
            lp_cpu = lp.detach().cpu().contiguous()
            h_full.update(lp_cpu.view(torch.uint32).numpy().tobytes())
            tok = int(cur_logits.argmax(dim=-1).item())
            argmax_ids.append(tok)
            gen_toks.append(tok)
            chosen_lps.append(float(lp_cpu[tok].item()))
            if step < SLICE_STEPS:
                slice_32.append(lp_cpu)
            if step + 1 < N_GEN:
                next_t = torch.tensor([[tok]], dtype=torch.long, device=dev)
                out = model(input_ids=next_t, past_key_values=past, use_cache=True)
                past = out.past_key_values
                cur_logits = out.logits[0, -1, :].contiguous()
        full_ids = torch.tensor([feynman_ids + gen_toks], dtype=torch.long)
        audit_payload_or_result = {
            "prompt_len": L_prompt,
            "n_gen": N_GEN,
            "vocab_size": int(cur_logits.numel()),
            "full_ids": full_ids,
            "gen_ids": torch.tensor(gen_toks, dtype=torch.long),
            "argmax_ids": torch.tensor(argmax_ids, dtype=torch.long),
            "chosen_lps": torch.tensor(chosen_lps, dtype=torch.float32),
            "slice_32_lps": torch.stack(slice_32, dim=0),
            "h100_decode_sha256": h_full.hexdigest(),
        }
        print(
            f"[h100][Qwen3.5-9B][{stack}] 63.6M audit sha256={audit_payload_or_result['h100_decode_sha256'][:16]}",
            flush=True,
        )
    elif tag == "b200" and h100_audit_in is not None:
        print(f"[b200][Qwen3.5-9B][{stack}] Running single-pass prefill RL audit on H100 trajectory...", flush=True)
        full_ids = h100_audit_in["full_ids"].to(dev)
        L_p = int(h100_audit_in["prompt_len"])
        n_g = int(h100_audit_in["n_gen"])
        vocab = int(h100_audit_in["vocab_size"])
        # Single-pass prefill on full_ids[:, :-1] predicts positions [L_p - 1 .. L_p - 1 + n_g - 1]
        out_p = model(input_ids=full_ids[:, :-1], use_cache=False)
        logits_all = out_p.logits[0, L_p - 1 : L_p - 1 + n_g, :].contiguous()
        assert logits_all.shape == (n_g, vocab), f"Unexpected prefill logits shape {logits_all.shape}"

        h_b200 = hashlib.sha256()
        b200_chosen_lps = []
        b200_argmax = []
        b200_slice_32 = []
        gen_ids_cpu = h100_audit_in["gen_ids"]
        for step in range(n_g):
            lp = F.log_softmax(logits_all[step].float(), dim=-1)
            lp_cpu = lp.detach().cpu().contiguous()
            h_b200.update(lp_cpu.view(torch.uint32).numpy().tobytes())
            tok = int(gen_ids_cpu[step].item())
            b200_chosen_lps.append(float(lp_cpu[tok].item()))
            b200_argmax.append(int(logits_all[step].argmax(dim=-1).item()))
            if step < SLICE_STEPS:
                b200_slice_32.append(lp_cpu)

        b200_sha = h_b200.hexdigest()
        h100_sha = str(h100_audit_in["h100_decode_sha256"])
        s_chosen = h100_audit_in["chosen_lps"]
        t_chosen = torch.tensor(b200_chosen_lps, dtype=torch.float32)
        chosen_flips = int((s_chosen.view(torch.uint32) != t_chosen.view(torch.uint32)).sum().item())
        argmax_mismatches = int((h100_audit_in["argmax_ids"] != torch.tensor(b200_argmax, dtype=torch.long)).sum().item())

        s_slice = h100_audit_in["slice_32_lps"]
        t_slice = torch.stack(b200_slice_32, dim=0)
        slice_flips = int((s_slice.view(torch.uint32) != t_slice.view(torch.uint32)).sum().item())

        # Full-vocab KL(p_sampler || p_trainer) over the 32-step slice
        diff_slice = s_slice - t_slice
        kl_per_step = (torch.exp(s_slice) * diff_slice).sum(dim=-1)
        mean_kl = float(kl_per_step.mean().item()) if slice_flips > 0 else 0.0
        max_kl = float(kl_per_step.max().item()) if slice_flips > 0 else 0.0

        # Importance sampling ratio error over all 256 chosen tokens
        diff_chosen = t_chosen - s_chosen
        max_abs_is_err = float((torch.exp(diff_chosen) - 1.0).abs().max().item()) if chosen_flips > 0 else 0.0

        audit_payload_or_result = {
            "sampler": "NVIDIA H100 (sm_90, T=1 autoregressive recurrent decode)",
            "trainer": "NVIDIA B200 (sm_100a, T=L_p+N_gen single-pass prefill)",
            "total_logprobs_hashed": n_g * vocab,
            "full_63M_fp32_sha256_identical": h100_sha == b200_sha,
            "h100_decode_sha256": h100_sha,
            "b200_prefill_sha256": b200_sha,
            "chosen_token_fp32_bit_flips": chosen_flips,
            "argmax_token_mismatches": argmax_mismatches,
            "slice_32x248320_fp32_bit_flips": slice_flips,
            "slice_total_elements": SLICE_STEPS * vocab,
            "mean_kl_sampler_trainer": mean_kl,
            "max_kl_sampler_trainer": max_kl,
            "max_abs_is_ratio_err": max_abs_is_err,
        }
        print(
            f"[b200][Qwen3.5-9B][{stack}] RL audit: sha_match={h100_sha == b200_sha}, "
            f"chosen_flips={chosen_flips}/{n_g}, slice_flips={slice_flips}/{SLICE_STEPS * vocab}, "
            f"mean_kl={mean_kl:.3e}, max_is_err={max_abs_is_err:.3e}",
            flush=True,
        )

    return stack_res, audit_payload_or_result


def _summary_ratios(stacks: dict[str, Any]) -> dict[str, float]:
    s_tps = stacks["stock"]["multi_batch_output_tok_per_s"]
    t_tps = stacks["tml"]["multi_batch_output_tok_per_s"]
    o_tps = stacks["ours"]["multi_batch_output_tok_per_s"]
    s_w = stacks["stock"]["multi_batch_serve_wall_s"]
    t_w = stacks["tml"]["multi_batch_serve_wall_s"]
    return {
        "ours_speedup_vs_tml_serving": round(o_tps / t_tps, 3),
        "ours_speedup_vs_stock_serving": round(o_tps / s_tps, 3),
        "ours_pct_of_stock_serving": round(100.0 * o_tps / s_tps, 1),
        "tml_slowdown_vs_stock_serving": round(t_w / s_w, 3),
    }


def _run_all_on_gpu(tag: str) -> dict[str, Any]:
    os.environ["HF_HOME"] = "/hf-cache"
    os.environ["HF_HUB_CACHE"] = "/hf-cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/repo/src")

    import batch_invariant_ops.batch_invariant_ops as tml_mod
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    import fleet_invariant_ops as fio
    from fleet_invariant_ops.hybrid import patch_hf_hybrid_modules
    from fleet_invariant_ops.moe import patch_hf_moe_modules

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    wheels = _detect_wheel_state()
    init_meta = fio.init_fleet_invariant_ops(dev)
    print(f"[{tag}] {props.name} (sm_{props.major}{props.minor}) | wheels={wheels}", flush=True)

    out: dict[str, Any] = {
        "tag": tag,
        "device_name": str(props.name),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "tcgen05_available": bool(init_meta.get("tcgen05_extension", {}).get("available", False)),
        "environment": wheels,
    }

    # ==================================================================
    # MODEL 1: thinkingmachines/Inkling-2-Mini (stock, tml, ours)
    # ==================================================================
    ink_id = "thinkingmachines/Inkling-2-Mini"
    print(f"\n[{tag}] === Loading {ink_id} ===", flush=True)
    ink_tok = AutoTokenizer.from_pretrained(ink_id, local_files_only=True)
    ink_cfg = AutoConfig.from_pretrained(ink_id, local_files_only=True)
    if hasattr(ink_cfg, "quantization_config"):
        ink_cfg.quantization_config = None
    ink_model = Inkling2LoopForConditionalGeneration.from_pretrained(
        ink_id,
        config=ink_cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    ink_feynman_ids = ink_tok.encode(PROMPT_FEYNMAN, add_special_tokens=True)

    ink_stacks: dict[str, Any] = {}
    with torch.no_grad():
        ink_stacks["stock"] = _eval_inkling_stack(tag, "stock", ink_model, ink_tok, ink_feynman_ids, dev)

    with tml_mod.set_batch_invariant_mode(True), torch.no_grad():
        ink_stacks["tml"] = _eval_inkling_stack(tag, "tml", ink_model, ink_tok, ink_feynman_ids, dev)

    ink_moe_patch = patch_hf_moe_modules(ink_model)
    ink_hyb_patch = patch_hf_hybrid_modules(ink_model)
    print(f"[{tag}][Inkling-2-Mini] patched moe={ink_moe_patch} hybrid={ink_hyb_patch}", flush=True)
    with fio.set_batch_invariant_mode(True), torch.no_grad():
        ink_stacks["ours"] = _eval_inkling_stack(tag, "ours", ink_model, ink_tok, ink_feynman_ids, dev)

    out["inkling_2_mini"] = {
        "prompt_seq_len": len(ink_feynman_ids),
        "patch_info": {"moe": ink_moe_patch, "hybrid": ink_hyb_patch},
        "stacks": ink_stacks,
        "summary_ratios": _summary_ratios(ink_stacks),
    }

    del ink_model, ink_tok, ink_cfg
    gc.collect()
    torch.cuda.empty_cache()

    # ==================================================================
    # MODEL 2: Qwen/Qwen3.5-9B (stock, tml, ours + 63.6M RL audit)
    # ==================================================================
    q_id = "Qwen/Qwen3.5-9B"
    print(f"\n[{tag}] === Loading {q_id} ===", flush=True)
    q_tok = AutoTokenizer.from_pretrained(q_id, local_files_only=True)
    q_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        q_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    q_feynman_ids = q_tok.encode(PROMPT_FEYNMAN, add_special_tokens=True)

    h100_audit_data: dict[str, Any] | None = None
    if tag == "b200":
        vol.reload()
        h100_audit_data = torch.load(TMP_AUDIT_VOL_PATH, map_location="cpu", weights_only=False)

    q_stacks: dict[str, Any] = {}
    q_audit_out: dict[str, Any] = {}
    try:
        with torch.no_grad():
            q_stacks["stock"], q_audit_out["stock"] = _eval_qwen35_stack(
                tag, "stock", q_model, q_tok, q_feynman_ids, dev,
                h100_audit_in=h100_audit_data["stock"] if h100_audit_data else None,
            )

        with tml_mod.set_batch_invariant_mode(True), torch.no_grad():
            q_stacks["tml"], q_audit_out["tml"] = _eval_qwen35_stack(
                tag, "tml", q_model, q_tok, q_feynman_ids, dev,
                h100_audit_in=h100_audit_data["tml"] if h100_audit_data else None,
            )

        q_hyb_patch = patch_hf_hybrid_modules(q_model)
        print(f"[{tag}][Qwen3.5-9B] patched hybrid={q_hyb_patch}", flush=True)
        with fio.set_batch_invariant_mode(True), torch.no_grad():
            q_stacks["ours"], q_audit_out["ours"] = _eval_qwen35_stack(
                tag, "ours", q_model, q_tok, q_feynman_ids, dev,
                h100_audit_in=h100_audit_data["ours"] if h100_audit_data else None,
            )

        if tag == "h100":
            torch.save(q_audit_out, TMP_AUDIT_VOL_PATH)
            vol.commit()
    finally:
        if tag == "b200" and os.path.exists(TMP_AUDIT_VOL_PATH):
            os.remove(TMP_AUDIT_VOL_PATH)
            vol.commit()

    out["qwen3_5_9b"] = {
        "prompt_seq_len": len(q_feynman_ids),
        "patch_info": {"hybrid": q_hyb_patch},
        "stacks": q_stacks,
        "summary_ratios": _summary_ratios(q_stacks),
    }
    if tag == "b200":
        out["qwen3_5_9b"]["hybrid_rl_h100_decode_to_b200_prefill"] = q_audit_out

    del q_model, q_tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


@app.function(image=base_image, gpu="H100", cpu=4.0, volumes={"/hf-cache": vol}, timeout=1800)
def run_h100() -> str:
    return json.dumps(_run_all_on_gpu("h100"))


@app.function(image=base_image, gpu="B200", cpu=4.0, volumes={"/hf-cache": vol}, timeout=1800)
def run_b200() -> str:
    return json.dumps(_run_all_on_gpu("b200"))


@app.local_entrypoint()
def main() -> None:
    print("Running Deliverable 1 sequentially: H100 -> B200 (1 GPU at a time)...")
    h100_res = json.loads(run_h100.remote())
    b200_res = json.loads(run_b200.remote())

    cross_chip = {
        "inkling_2_mini_solo_bf16_sha256_match": {
            st: (
                h100_res["inkling_2_mini"]["stacks"][st]["solo_logits_bf16_sha256"]
                == b200_res["inkling_2_mini"]["stacks"][st]["solo_logits_bf16_sha256"]
            )
            for st in ("stock", "tml", "ours")
        },
        "inkling_2_mini_solo_lp32_sha256_match": {
            st: (
                h100_res["inkling_2_mini"]["stacks"][st]["solo_lp32_sha256"]
                == b200_res["inkling_2_mini"]["stacks"][st]["solo_lp32_sha256"]
            )
            for st in ("stock", "tml", "ours")
        },
        "inkling_2_mini_decode_24tok_sha256_match": {
            st: (
                h100_res["inkling_2_mini"]["stacks"][st]["decode_24tok_last_logits_bf16_sha256"]
                == b200_res["inkling_2_mini"]["stacks"][st]["decode_24tok_last_logits_bf16_sha256"]
            )
            for st in ("stock", "tml", "ours")
        },
        "qwen3_5_9b_solo_bf16_sha256_match": {
            st: (
                h100_res["qwen3_5_9b"]["stacks"][st]["solo_logits_bf16_sha256"]
                == b200_res["qwen3_5_9b"]["stacks"][st]["solo_logits_bf16_sha256"]
            )
            for st in ("stock", "tml", "ours")
        },
        "qwen3_5_9b_solo_lp32_sha256_match": {
            st: (
                h100_res["qwen3_5_9b"]["stacks"][st]["solo_lp32_sha256"]
                == b200_res["qwen3_5_9b"]["stacks"][st]["solo_lp32_sha256"]
            )
            for st in ("stock", "tml", "ours")
        },
        "qwen3_5_9b_decode_32tok_sha256_match": {
            st: (
                h100_res["qwen3_5_9b"]["stacks"][st]["decode_32tok_last_logits_bf16_sha256"]
                == b200_res["qwen3_5_9b"]["stacks"][st]["decode_32tok_last_logits_bf16_sha256"]
            )
            for st in ("stock", "tml", "ours")
        },
    }

    combined = {
        "models": [
            "thinkingmachines/Inkling-2-Mini",
            "Qwen/Qwen3.5-9B",
        ],
        "cross_chip_h100_vs_b200_parity": cross_chip,
        "h100": h100_res,
        "b200": b200_res,
    }

    OUT_JSON_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_LOCAL.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Deliverable 1 -> {OUT_JSON_LOCAL}")
    print(json.dumps(cross_chip, indent=2))
