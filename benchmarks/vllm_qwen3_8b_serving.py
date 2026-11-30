"""
Refreshed 1,000-sequence `Qwen/Qwen3-8B` `vLLM` V1 continuous-batching + CUDA Graph
benchmark on `H100` (`sm_90`) and `B200` (`sm_100`) across `stock`, `tml`, and `ours`,
with hard `SHA-256` bit-identity assertions against the canonical baseline digests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("fio-refresh-vllm-qwen3-8b")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "qwen3_8b_serving_and_rl_results.json"

EXPECTED_OURS_STEP0_SHA = "8962d7a0ccf3af4f08e15de86d9f98e2cadc2c6e17f2caf70b0d9847a4c2f62d"
EXPECTED_OURS_TOKENS_SHA = "8b14492b5eec8dcbb6e0eaa4546f7dce7443eff06b12e1fdfa01a1034e9ffe63"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system vllm pytest",
        "uv pip install --system 'git+https://github.com/thinking-machines-lab/batch_invariant_ops.git'",
    )
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/workspace/src")
)

hf_vol = modal.Volume.from_name("fio-hf-model-cache")

WORKER_SCRIPT = r'''
import glob
import hashlib
import json
import os
import random
import struct
import sys
import time

sys.path.insert(0, "/workspace/src")

os.environ["HF_HOME"] = "/hf-cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

stack = sys.argv[1]
out_json = sys.argv[2]

import torch

device_name = torch.cuda.get_device_name(0)
props = torch.cuda.get_device_properties(0)
cc = f"sm_{props.major}{props.minor}"

snaps = glob.glob("/hf-cache/models--Qwen--Qwen3-8B/snapshots/*")
model_path = snaps[0]

if stack == "stock":
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    extra_llm_kwargs = {}
elif stack == "tml":
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    extra_llm_kwargs = {}
elif stack == "ours":
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    from fleet_invariant_ops.vllm_backend import enable_vllm_fleet_invariant_mode
    hook_info = enable_vllm_fleet_invariant_mode()
    print("[ours] enabled:", hook_info, flush=True)
    extra_llm_kwargs = {
        "block_size": 64,
        "attention_config": {"backend": "TRITON_ATTN"},
    }
else:
    raise ValueError(f"Unknown stack: {stack}")

from vllm import LLM, SamplingParams

t_init0 = time.perf_counter()
llm = LLM(
    model=model_path,
    dtype="bfloat16",
    gpu_memory_utilization=0.85,
    max_model_len=2048,
    max_num_seqs=256,
    enable_prefix_caching=False,
    enforce_eager=False,
    **extra_llm_kwargs,
)
init_s = time.perf_counter() - t_init0
print(f"[{stack}] LLM init took {init_s:.2f}s on {device_name} ({cc})", flush=True)

FEYNMAN_PROMPT = "Tell me about Richard Feynman"
TOPICS = [
    "quantum electrodynamics and path integrals",
    "distributed consensus algorithms like Raft and Paxos",
    "floating-point arithmetic and IEEE 754 rounding modes",
    "GPU warp scheduling and tensor core pipelines",
    "the history of statistical mechanics and entropy",
    "compiler loop tiling and register allocation",
    "dynamic programming over semirings and shortest paths",
    "transformer attention and KV cache paging",
    "reinforcement learning policy gradients and variance reduction",
    "error-correcting codes and finite field arithmetic",
    "memory hierarchies, L2 cache partitioning, and HBM bandwidth",
    "cryptographic hash functions and Merkle trees",
]
FILLER_SENTENCES = [
    "Provide a structured explanation with concrete examples and key definitions.",
    "Contrast theoretical bounds with practical engineering tradeoffs in modern systems.",
    "Include historical context and explain why earlier approaches hit scaling limits.",
    "Walk through the mathematical intuition step by step without skipping key assumptions.",
    "Discuss edge cases, failure modes, and how practitioners diagnose them in production.",
    "Summarize the main takeaways clearly at the end of your response.",
]

def build_workload():
    rng = random.Random(20261129)
    total_reqs = 1000
    n_probes = 100
    probe_stride = total_reqs // n_probes
    probe_indices = set(sorted(range(0, total_reqs, probe_stride))[:n_probes])

    prompts = []
    params = []
    probe_max_toks = 128
    for i in range(total_reqs):
        if i in probe_indices:
            prompts.append(FEYNMAN_PROMPT)
            params.append(SamplingParams(temperature=0.0, max_tokens=probe_max_toks, logprobs=5))
        else:
            topic = TOPICS[rng.randrange(len(TOPICS))]
            n_extra = rng.randint(1, 14)
            body = " ".join(FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))] for _ in range(n_extra))
            prompts.append(f"Request #{i}: Explain {topic}. {body}")
            max_t = rng.randint(48, 192)
            params.append(SamplingParams(temperature=0.0, max_tokens=max_t))
    return prompts, params, sorted(probe_indices), probe_max_toks

prompts, params, probe_indices, probe_max_toks = build_workload()

# Warmup 2 tiny requests (excluded from timed benchmark)
_ = llm.generate(["Hello world", "What is 2+2?"], SamplingParams(temperature=0.0, max_tokens=8))
torch.cuda.synchronize()

# 1. Solo B=1 Feynman probe (reference!)
solo_sp = SamplingParams(temperature=0.0, max_tokens=probe_max_toks, logprobs=5)
solo_out = llm.generate([FEYNMAN_PROMPT], solo_sp)[0].outputs[0]
solo_text = solo_out.text
solo_tok_ids = list(solo_out.token_ids)

def hash_step0_logprobs(out_obj):
    lp0 = out_obj.logprobs[0]
    items = sorted(lp0.items(), key=lambda kv: (kv[1].rank, kv[0]))
    buf = bytearray()
    for tid, lp_entry in items:
        buf.extend(struct.pack("<if", int(tid), float(lp_entry.logprob)))
    return hashlib.sha256(bytes(buf)).hexdigest(), [(int(tid), float(lp_entry.logprob)) for tid, lp_entry in items]

solo_lp0_sha, solo_lp0_vals = hash_step0_logprobs(solo_out)
solo_toks_sha = hashlib.sha256(json.dumps(solo_tok_ids).encode("utf-8")).hexdigest()

# 2. Timed serving run (all 1,000 requests submitted together to vLLM continuous batching engine!)
torch.cuda.synchronize()
t0 = time.perf_counter()
outputs = llm.generate(prompts, params)
torch.cuda.synchronize()
wall_s = time.perf_counter() - t0

total_out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
total_in_tokens = sum(len(o.prompt_token_ids) for o in outputs)
out_tok_per_s = total_out_tokens / wall_s

probe_texts = [outputs[i].outputs[0].text for i in probe_indices]
probe_tok_lists = [list(outputs[i].outputs[0].token_ids) for i in probe_indices]
probe_lp0_shas = [hash_step0_logprobs(outputs[i].outputs[0])[0] for i in probe_indices]

unique_texts_incl_solo = len(set(probe_texts) | {solo_text})
unique_tok_seqs_incl_solo = len({tuple(t) for t in probe_tok_lists} | {tuple(solo_tok_ids)})
lp0_mismatches_vs_solo = sum(1 for h in probe_lp0_shas if h != solo_lp0_sha)
tok_seq_mismatches_vs_solo = sum(1 for t in probe_tok_lists if t != solo_tok_ids)

res = {
    "stack": stack,
    "mode": "full",
    "device_name": device_name,
    "compute_capability": cc,
    "init_seconds": round(init_s, 3),
    "num_requests": len(prompts),
    "num_feynman_probes": len(probe_indices),
    "total_input_tokens": total_in_tokens,
    "total_output_tokens": total_out_tokens,
    "wall_seconds": round(wall_s, 4),
    "output_tok_per_s": round(out_tok_per_s, 2),
    "unique_completions_including_solo": unique_texts_incl_solo,
    "unique_token_seqs_including_solo": unique_tok_seqs_incl_solo,
    "probe_token_seq_mismatches_vs_solo": tok_seq_mismatches_vs_solo,
    "probe_step0_logprob_mismatches_vs_solo": lp0_mismatches_vs_solo,
    "solo_step0_logprobs_sha256": solo_lp0_sha,
    "solo_step0_logprobs_top5": solo_lp0_vals,
    "solo_token_ids_sha256": solo_toks_sha,
    "sample_feynman_text": solo_text[:240],
}
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)
print(f"[{stack}] RESULT:", json.dumps({k: v for k, v in res.items() if k != "solo_step0_logprobs_top5"}), flush=True)
'''


def _run_on_gpu(tag: str) -> dict:
    import torch

    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    cc = f"sm_{props.major}{props.minor}"

    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/src"

    worker_path = "/tmp/run_vllm_worker.py"
    with open(worker_path, "w", encoding="utf-8") as fh:
        fh.write(WORKER_SCRIPT)

    stacks_out = {}
    # Run `ours` FIRST to verify SHA-256 invariance immediately before spending time on `stock` and `tml`!
    for st in ("ours", "stock", "tml"):
        out_p = f"/tmp/res_{st}.json"
        if os.path.exists(out_p):
            os.remove(out_p)
        print(f"\n================ [{tag}] RUNNING vLLM STACK: {st} ================", flush=True)
        pr = subprocess.run(
            [sys.executable, worker_path, st, out_p],
            env=env,
            text=True,
        )
        if pr.returncode != 0:
            raise RuntimeError(f"Worker failed on {tag} stack={st} rc={pr.returncode}")
        with open(out_p, encoding="utf-8") as fh:
            data = json.load(fh)
        if st == "ours":
            assert data["total_input_tokens"] == 102493, f"[{tag}] unexpected input tokens: {data['total_input_tokens']}"
            assert data["total_output_tokens"] == 123462, f"[{tag}] unexpected output tokens: {data['total_output_tokens']}"
            assert data["probe_token_seq_mismatches_vs_solo"] == 0, f"[{tag}] probe token mismatch!"
            assert data["probe_step0_logprob_mismatches_vs_solo"] == 0, f"[{tag}] probe logprob mismatch!"
            assert data["solo_step0_logprobs_sha256"] == EXPECTED_OURS_STEP0_SHA, (
                f"[{tag}] SHA-256 CHANGED! got {data['solo_step0_logprobs_sha256']} vs {EXPECTED_OURS_STEP0_SHA}"
            )
            assert data["solo_token_ids_sha256"] == EXPECTED_OURS_TOKENS_SHA, (
                f"[{tag}] TOKENS SHA-256 CHANGED! got {data['solo_token_ids_sha256']} vs {EXPECTED_OURS_TOKENS_SHA}"
            )
        stacks_out[st] = data

    s_w = stacks_out["stock"]["wall_seconds"]
    t_w = stacks_out["tml"]["wall_seconds"]
    o_w = stacks_out["ours"]["wall_seconds"]
    s_tps = stacks_out["stock"]["output_tok_per_s"]
    t_tps = stacks_out["tml"]["output_tok_per_s"]
    o_tps = stacks_out["ours"]["output_tok_per_s"]

    return {
        "tag": tag,
        "device_name": device_name,
        "compute_capability": cc,
        "model": "Qwen/Qwen3-8B",
        "serving": {
            "stock": stacks_out["stock"],
            "tml": stacks_out["tml"],
            "ours": stacks_out["ours"],
            "summary_ratios": {
                "tml_slowdown_vs_stock": round(t_w / s_w, 3),
                "ours_slowdown_vs_stock": round(o_w / s_w, 3),
                "tml_pct_of_stock_throughput": round(100.0 * t_tps / s_tps, 2),
                "ours_pct_of_stock_throughput": round(100.0 * o_tps / s_tps, 2),
                "ours_speedup_vs_tml": round(o_tps / t_tps, 3),
            },
        },
    }


@app.function(image=image, gpu="H100!", cpu=8.0, volumes={"/hf-cache": hf_vol}, timeout=1800)
def run_h100() -> dict:
    return _run_on_gpu("h100")


@app.function(image=image, gpu="B200", cpu=8.0, volumes={"/hf-cache": hf_vol}, timeout=1800)
def run_b200() -> dict:
    return _run_on_gpu("b200")


@app.local_entrypoint()
def main() -> None:
    print("Launching 1x H100 + 1x B200 in parallel (2 GPUs total)...")
    h_call = run_h100.spawn()
    b_call = run_b200.spawn()
    h100_res = h_call.get()
    b200_res = b_call.get()

    cross_chip = {}
    for k in ("stock", "tml", "ours"):
        hk = h100_res["serving"][k]
        bk = b200_res["serving"][k]
        cross_chip[k] = {
            "h100_eq_b200_completion_tokens": hk["solo_token_ids_sha256"] == bk["solo_token_ids_sha256"],
            "h100_eq_b200_step0_logprob_sha256": hk["solo_step0_logprobs_sha256"] == bk["solo_step0_logprobs_sha256"],
            "h100_step0_sha256": hk["solo_step0_logprobs_sha256"],
            "b200_step0_sha256": bk["solo_step0_logprobs_sha256"],
            "h100_tokens_sha256": hk["solo_token_ids_sha256"],
            "b200_tokens_sha256": bk["solo_token_ids_sha256"],
        }

    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    combined = {
        "model": existing.get("model", "Qwen/Qwen3-8B"),
        "benchmark": existing.get(
            "benchmark",
            "Horace He 1,000-sequence vLLM serving (100 interleaved greedy Feynman probes + 900 dynamic-length requests, CUDA Graphs enabled, prefix caching disabled)",
        ),
        "cross_chip_feynman_step0_sha256_identical": cross_chip["ours"]["h100_eq_b200_step0_logprob_sha256"],
        "cross_chip_h100_vs_b200_parity": cross_chip,
        "serving_h100": h100_res,
        "serving_b200": b200_res,
    }
    if "crossfleet_rl_h100_tp2_to_b200_tp1" in existing:
        combined["crossfleet_rl_h100_tp2_to_b200_tp1"] = existing["crossfleet_rl_h100_tp2_to_b200_tp1"]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved refreshed serving results -> {OUT_JSON}")
    print("H100 summary:", json.dumps(h100_res["serving"]["summary_ratios"], indent=2))
    print("B200 summary:", json.dumps(b200_res["serving"]["summary_ratios"], indent=2))
    print("Cross-chip:", json.dumps(cross_chip, indent=2))
