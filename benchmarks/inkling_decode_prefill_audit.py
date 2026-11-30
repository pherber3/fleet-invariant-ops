"""
Cross-fleet `H100 T=1 decode -> B200 single-pass prefill` log-prob audit for
`thinkingmachines/Inkling-2-Mini`, matching the Qwen3.5-9B audit in `modern_2026_models.py`.

H100 greedily decodes 256 tokens one at a time (KV cache) for each stack and saves the
trajectory to the volume; B200 then scores the same tokens with one prefill pass and
compares every fp32 log-prob. The result is merged into
`modern_2026_inkling_qwen35_results.json` at `b200.inkling_2_mini.rl_h100_decode_to_b200_prefill`.

Usage: modal run benchmarks/inkling_decode_prefill_audit.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modern_2026_models import OUT_JSON_LOCAL, PROMPT_FEYNMAN, base_image, vol

app = modal.App("fio-inkling-decode-prefill-audit")
image = base_image.add_local_python_source("modern_2026_models")
TMP_VOL_PATH = "/hf-cache/.tmp_inkling_h100_decode_audit.pt"
N_GEN = 256
SLICE_STEPS = 32
INK_ID = "thinkingmachines/Inkling-2-Mini"


def _setup():
    os.environ["HF_HOME"] = "/hf-cache"
    os.environ["HF_HUB_CACHE"] = "/hf-cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/repo/src")
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

    import fleet_invariant_ops as fio

    dev = torch.device("cuda:0")
    fio.init_fleet_invariant_ops(dev)
    tok = AutoTokenizer.from_pretrained(INK_ID, local_files_only=True)
    cfg = AutoConfig.from_pretrained(INK_ID, local_files_only=True)
    if hasattr(cfg, "quantization_config"):
        cfg.quantization_config = None
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        INK_ID, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map={"": 0}, local_files_only=True,
    ).eval()
    return dev, model, tok.encode(PROMPT_FEYNMAN, add_special_tokens=True)


def _stack_contexts(model):
    """Yield (stack, context manager) in the same order and patching as `modern_2026_models.py`."""
    import batch_invariant_ops.batch_invariant_ops as tml_mod

    import fleet_invariant_ops as fio
    from fleet_invariant_ops.hybrid import patch_hf_hybrid_modules
    from fleet_invariant_ops.moe import patch_hf_moe_modules

    yield "stock", None
    yield "tml", tml_mod.set_batch_invariant_mode(True)
    patch_hf_moe_modules(model)
    patch_hf_hybrid_modules(model)
    yield "ours", fio.set_batch_invariant_mode(True)


def _decode(model, ids: list[int], dev) -> dict[str, Any]:
    import hashlib

    import torch
    import torch.nn.functional as F

    h = hashlib.sha256()
    chosen, argmax, gen, sl = [], [], [], []
    out = model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1, :].contiguous()
    for step in range(N_GEN):
        lp = F.log_softmax(logits.float(), dim=-1).cpu().contiguous()
        h.update(lp.view(torch.uint32).numpy().tobytes())
        t = int(logits.argmax().item())
        argmax.append(t)
        gen.append(t)
        chosen.append(float(lp[t].item()))
        if step < SLICE_STEPS:
            sl.append(lp)
        if step + 1 < N_GEN:
            out = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1, :].contiguous()
    return {
        "prompt_len": len(ids), "vocab_size": int(logits.numel()),
        "full_ids": torch.tensor([ids + gen]), "gen_ids": torch.tensor(gen),
        "argmax_ids": torch.tensor(argmax), "chosen_lps": torch.tensor(chosen, dtype=torch.float32),
        "slice_lps": torch.stack(sl), "h100_decode_sha256": h.hexdigest(),
    }


def _prefill_compare(model, a: dict[str, Any], dev) -> dict[str, Any]:
    import hashlib

    import torch
    import torch.nn.functional as F

    L, V = a["prompt_len"], a["vocab_size"]
    logits = model(input_ids=a["full_ids"][:, :-1].to(dev), use_cache=False).logits[0, L - 1 : L - 1 + N_GEN, :]
    h = hashlib.sha256()
    chosen, argmax, sl = [], [], []
    for step in range(N_GEN):
        lp = F.log_softmax(logits[step].float(), dim=-1).cpu().contiguous()
        h.update(lp.view(torch.uint32).numpy().tobytes())
        chosen.append(float(lp[int(a["gen_ids"][step])].item()))
        argmax.append(int(logits[step].argmax().item()))
        if step < SLICE_STEPS:
            sl.append(lp)
    t_chosen = torch.tensor(chosen, dtype=torch.float32)
    t_slice = torch.stack(sl)
    chosen_flips = int((a["chosen_lps"].view(torch.uint32) != t_chosen.view(torch.uint32)).sum())
    slice_flips = int((a["slice_lps"].view(torch.uint32) != t_slice.view(torch.uint32)).sum())
    kl = (torch.exp(a["slice_lps"]) * (a["slice_lps"] - t_slice)).sum(dim=-1)
    return {
        "sampler": "NVIDIA H100 (sm_90, T=1 autoregressive decode with KV cache)",
        "trainer": "NVIDIA B200 (sm_100a, T=L_p+N_gen single-pass prefill)",
        "n_gen": N_GEN,
        "total_logprobs_hashed": N_GEN * V,
        "full_fp32_sha256_identical": a["h100_decode_sha256"] == h.hexdigest(),
        "h100_decode_sha256": a["h100_decode_sha256"],
        "b200_prefill_sha256": h.hexdigest(),
        "chosen_token_fp32_bit_flips": chosen_flips,
        "argmax_token_mismatches": int((a["argmax_ids"] != torch.tensor(argmax)).sum()),
        "slice_fp32_bit_flips": slice_flips,
        "slice_total_elements": SLICE_STEPS * V,
        "mean_kl_sampler_trainer": float(kl.mean()) if slice_flips else 0.0,
        "max_kl_sampler_trainer": float(kl.max()) if slice_flips else 0.0,
    }


def _run(stage: str) -> dict[str, Any]:
    import contextlib

    import torch

    dev, model, ids = _setup()
    audits = torch.load(TMP_VOL_PATH, map_location="cpu", weights_only=False) if stage == "b200" else None
    res: dict[str, Any] = {}
    for st, ctx in _stack_contexts(model):
        with ctx or contextlib.nullcontext(), torch.no_grad():
            res[st] = _decode(model, ids, dev) if stage == "h100" else _prefill_compare(model, audits[st], dev)
        print(f"[{stage}][{st}] done", flush=True)
    if stage == "h100":
        torch.save(res, TMP_VOL_PATH)
        vol.commit()
        return {}
    os.remove(TMP_VOL_PATH)
    vol.commit()
    return res


@app.function(image=image, gpu="H100", cpu=4.0, volumes={"/hf-cache": vol}, timeout=1800)
def run_h100() -> dict[str, Any]:
    return _run("h100")


@app.function(image=image, gpu="B200", cpu=4.0, volumes={"/hf-cache": vol}, timeout=1800)
def run_b200() -> dict[str, Any]:
    vol.reload()
    return _run("b200")


@app.local_entrypoint()
def main() -> None:
    run_h100.remote()
    audit = run_b200.remote()
    data = json.loads(OUT_JSON_LOCAL.read_text(encoding="utf-8"))
    data["b200"]["inkling_2_mini"]["rl_h100_decode_to_b200_prefill"] = audit
    OUT_JSON_LOCAL.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for st, r in audit.items():
        print(st, {k: r[k] for k in ("chosen_token_fp32_bit_flips", "argmax_token_mismatches", "full_fp32_sha256_identical")})
