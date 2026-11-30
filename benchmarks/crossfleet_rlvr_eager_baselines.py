"""
Modal 300-Step Disaggregated Cross-Fleet On-Policy RLVR Experiment (`Qwen/Qwen3-8B`):
  - Rollout Sampler: `2x NVIDIA H100` (`sm_90`, `TP = 2` autoregressive decode, `B = 64` = `8` prompts x `G = 8` rollouts)
  - Policy Learner:  `1x NVIDIA B200` (`sm_100a`, `TP = 1` batched prefill + LoRA backward, `K_inner = 1`, `beta_kl = 0.0`)
  - Scale:           `300` RL optimizer steps x `64` rollouts/step = `19,200` rollouts per arm (`76,800` rollouts across 4 parallel arms)
  - 4 Parallel Arms (matching Horace He's "True on-policy RL" + TML cross-TP stress test):
      1. `stock_no_is`:        Stock (`cuBLAS + SDPA + NCCL`), pure on-policy PG without IS weighting
      2. `stock_tis`:          Stock (`cuBLAS + SDPA + NCCL`), with Truncated Importance Sampling (`C = 2.0`, Lambert Eq. 73 / Yao et al. 2025)
      3. `tml_no_is`:          Upstream `thinking-machines-lab/batch_invariant_ops` (`TP = 2` NCCL -> `TP = 1`), without IS weighting
      4. `ours_true_onpolicy`: `fleet_invariant_ops` (`NVLinkOneShotButterfly` `TP = 2` -> `_tp_slab_bfly_gemm` `TP = 1`), true `KL = 0` on-policy PG

Saves full 300-step trajectories & held-out eval curves to:
  `benchmarks/results/crossfleet_rlvr_300steps_qwen3_8b.json`
"""

import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
MODEL_ID = "Qwen/Qwen3-8B"

hf_vol = modal.Volume.from_name("fio-hf-model-cache", create_if_missing=True)

# Reuse the exact cached base image from modal_qwen3_8b_e2e.py!
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git")
    .run_commands(
        "pip install --no-cache-dir numpy && "
        "pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 && "
        "pip install --no-cache-dir 'transformers>=4.51.0' accelerate safetensors huggingface_hub hf_transfer"
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf-cache"})
    .add_local_dir(str(REPO_ROOT / "src"), "/workspace/fleet-invariant-ops/src")
)

app = modal.App("fio-crossfleet-rlvr-300steps", image=image)

LORA_START_LAYER = 24
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_SCALE = LORA_ALPHA / LORA_RANK
LORA_PROJS = ("wq", "wv", "wo", "wdown")
L_PREF = 112
N_GEN = 128
B_PROMPTS = 8
G_GROUP = 8
B_ROLL = B_PROMPTS * G_GROUP  # 64 rollouts / step
N_STEPS = 300


def _ensure_tml_and_model() -> Path:
    from huggingface_hub import snapshot_download

    tml_dir = Path("/tmp/upstream_tml_repo")
    if not (tml_dir / "batch_invariant_ops").exists():
        subprocess.run(["rm", "-rf", str(tml_dir)], check=False)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/thinking-machines-lab/batch_invariant_ops.git", str(tml_dir)],
            check=True,
        )
    if str(tml_dir) not in sys.path:
        sys.path.insert(0, str(tml_dir))

    snap = snapshot_download(
        MODEL_ID,
        cache_dir="/hf-cache",
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab*", "merges*"],
    )
    return Path(snap)


def _load_qwen3_state(snap: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    from safetensors import safe_open

    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    idx_path = snap / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = ["model.safetensors"]
        weight_map = None

    handles = {sf: safe_open(str(snap / sf), framework="pt", device="cpu") for sf in shard_files}

    def get_t(name: str) -> torch.Tensor:
        sf = weight_map[name] if weight_map is not None else shard_files[0]
        return handles[sf].get_tensor(name).to(torch.bfloat16).contiguous()

    n_layers = int(cfg["num_hidden_layers"])
    layers = []
    for i in range(n_layers):
        p = f"model.layers.{i}"
        layers.append(
            {
                "norm1": get_t(f"{p}.input_layernorm.weight"),
                "wq": get_t(f"{p}.self_attn.q_proj.weight"),
                "wk": get_t(f"{p}.self_attn.k_proj.weight"),
                "wv": get_t(f"{p}.self_attn.v_proj.weight"),
                "q_norm": get_t(f"{p}.self_attn.q_norm.weight"),
                "k_norm": get_t(f"{p}.self_attn.k_norm.weight"),
                "wo": get_t(f"{p}.self_attn.o_proj.weight"),
                "norm2": get_t(f"{p}.post_attention_layernorm.weight"),
                "wgate": get_t(f"{p}.mlp.gate_proj.weight"),
                "wup": get_t(f"{p}.mlp.up_proj.weight"),
                "wdown": get_t(f"{p}.mlp.down_proj.weight"),
            }
        )
    embed = get_t("model.embed_tokens.weight")
    final_norm = get_t("model.norm.weight")
    lm_head = embed if cfg.get("tie_word_embeddings", False) else get_t("lm_head.weight")
    return cfg, {"embed": embed, "final_norm": final_norm, "lm_head": lm_head, "layers": layers}


def _make_rn_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _fadd_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fsub_rn(a, b):
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fmul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fdiv_rn(a, b):
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def rmsnorm_rn_kernel(x_ptr, w_ptr, out_ptr, stride_xm, stride_om, D, eps, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sq = _fmul_rn(x, x)
        ms = _fdiv_rn(tl.sum(sq, axis=0), D.to(tl.float32))
        inv = libdevice.rsqrt(_fadd_rn(ms, eps))
        y = _fmul_rn(_fmul_rn(x, inv).to(tl.bfloat16).to(tl.float32), w)
        tl.store(out_ptr + row * stride_om + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def swiglu_rn_kernel(gate_ptr, up_ptr, out_ptr, n_elems, BLOCK_E: tl.constexpr):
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
    def rope_pos_rn_kernel(x_ptr, cos_ptr, sin_ptr, pos_ptr, out_ptr, H, stride_xm, stride_xh, stride_cs_p, HALF_D: tl.constexpr):
        row = tl.program_id(0)
        h = tl.program_id(1)
        pos = tl.load(pos_ptr + row)
        offs = tl.arange(0, HALF_D)
        base = row * stride_xm + h * stride_xh
        x0 = tl.load(x_ptr + base + offs).to(tl.float32)
        x1 = tl.load(x_ptr + base + HALF_D + offs).to(tl.float32)
        c = tl.load(cos_ptr + pos * stride_cs_p + offs)
        s = tl.load(sin_ptr + pos * stride_cs_p + offs)
        tl.store(out_ptr + base + offs, _fsub_rn(_fmul_rn(x0, c), _fmul_rn(x1, s)).to(tl.bfloat16))
        tl.store(out_ptr + base + HALF_D + offs, _fadd_rn(_fmul_rn(x0, s), _fmul_rn(x1, c)).to(tl.bfloat16))

    @triton.jit
    def paged_causal_attn_rn_kernel(
        q_ptr, k_cache_ptr, v_cache_ptr, slot_idx_ptr, q_pos_ptr, out_ptr,
        stride_qm, stride_qh,
        stride_ks, stride_kt, stride_kh,
        stride_vs, stride_vt, stride_vh,
        stride_om, stride_oh,
        sm_scale, GQA_RATIO: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_KV: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_q = tl.program_id(1)
        slot = tl.load(slot_idx_ptr + m)
        q_pos = tl.load(q_pos_ptr + m)
        h_kv = h_q // GQA_RATIO
        offs_d = tl.arange(0, HEAD_DIM)
        offs_kv = tl.arange(0, BLOCK_KV)

        q_vec = tl.load(q_ptr + m * stride_qm + h_q * stride_qh + offs_d).to(tl.float32)
        k_base = k_cache_ptr + slot * stride_ks + h_kv * stride_kh
        v_base = v_cache_ptr + slot * stride_vs + h_kv * stride_vh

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
        tl.store(out_ptr + m * stride_om + h_q * stride_oh + offs_d, _fdiv_rn(acc, l_i).to(tl.bfloat16))

    @triton.jit
    def lsm_chunked_rn_kernel(
        x_ptr, out_f32_ptr, stride_xm, stride_om, V,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, CHUNK_SIZE)
        m = tl.full((), -float("inf"), dtype=tl.float32)
        s = tl.full((), 0.0, dtype=tl.float32)
        for c in range(N_CHUNKS):
            col = c * CHUNK_SIZE + offs
            mask = col < V
            x = tl.load(x_ptr + row * stride_xm + col, mask=mask, other=-float("inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(x, axis=0))
            alpha = tl.where(m == -float("inf"), 0.0, libdevice.exp(_fsub_rn(m, m_new)))
            ex = tl.where(mask, libdevice.exp(_fsub_rn(x, m_new)), -0.0)
            s = _fadd_rn(_fmul_rn(s, alpha), tl.sum(ex, axis=0))
            m = m_new
        lse = _fadd_rn(m, libdevice.log(s))
        for c in range(N_CHUNKS):
            col = c * CHUNK_SIZE + offs
            mask = col < V
            x = tl.load(x_ptr + row * stride_xm + col, mask=mask, other=0.0).to(tl.float32)
            lp = _fsub_rn(x, lse)
            tl.store(out_f32_ptr + row * stride_om + col, lp, mask=mask)

    return {
        "rmsnorm": rmsnorm_rn_kernel,
        "swiglu": swiglu_rn_kernel,
        "rope": rope_pos_rn_kernel,
        "attn": paged_causal_attn_rn_kernel,
        "lsm": lsm_chunked_rn_kernel,
    }


def _build_verifiable_math_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build 160 deterministic multi-step verifiable math problems (128 train + 32 held-out eval)
    with exact integer answers calibrated for concise chain-of-thought RLVR within 96 tokens.
    """
    import numpy as np

    rng = np.random.default_rng(20261129)
    items: list[dict[str, Any]] = []

    # Type 1 (40 items): Modular power + product `(a^e + b * c) mod m`
    for _ in range(40):
        a = int(rng.integers(3, 12))
        e = int(rng.integers(3, 6))
        b = int(rng.integers(6, 24))
        c = int(rng.integers(5, 19))
        m = int(rng.choice([11, 13, 17, 19, 23, 29, 31]))
        ans = (pow(a, e, m) + (b * c) % m) % m
        q = f"Compute ({a}^{e} + {b}*{c}) mod {m}."
        items.append({"prompt": q, "answer": ans, "kind": "mod_arith"})

    # Type 2 (40 items): Linear 2x2 system asking for `p*x + q*y`
    for _ in range(40):
        x = int(rng.integers(-9, 13))
        y = int(rng.integers(-8, 12))
        if x == 0 and y == 0:
            x = 4
        a1, b1 = int(rng.integers(2, 6)), int(rng.integers(2, 5))
        a2, b2 = int(rng.integers(2, 5)), -int(rng.integers(2, 6))
        c1 = a1 * x + b1 * y
        c2 = a2 * x + b2 * y
        p, q_c = int(rng.integers(2, 5)), int(rng.integers(2, 5))
        ans = p * x + q_c * y
        q = f"If {a1}x + {b1}y = {c1} and {a2}x - {abs(b2)}y = {c2}, find {p}x + {q_c}y."
        items.append({"prompt": q, "answer": ans, "kind": "lin_sys"})

    # Type 3 (40 items): Difference of squares minus arithmetic progression
    for _ in range(40):
        u = int(rng.integers(25, 68))
        v = int(rng.integers(11, 24))
        n = int(rng.integers(6, 15))
        d = int(rng.integers(3, 8))
        s_ap = n * (2 * d + (n - 1) * d) // 2
        ans = (u * u - v * v) - s_ap
        q = f"Compute ({u}^2 - {v}^2) - ({d} + {2*d} + ... + {n*d})."
        items.append({"prompt": q, "answer": ans, "kind": "ap_diffsq"})

    # Type 4 (40 items): Inclusion-exclusion divisibility count in `1..N`
    coprime_pairs = [(3, 5, 7), (2, 5, 11), (3, 4, 7), (3, 5, 11), (2, 7, 9), (4, 5, 9), (3, 7, 10)]
    for i in range(40):
        p1, p2, p3 = coprime_pairs[i % len(coprime_pairs)]
        N = int(rng.integers(90, 320))
        cnt = sum(1 for k in range(1, N + 1) if (k % p1 == 0 or k % p2 == 0) and (k % p3 != 0))
        q = f"How many integers in 1..{N} are divisible by {p1} or {p2}, but not by {p3}?"
        items.append({"prompt": q, "answer": cnt, "kind": "incl_excl"})

    perm = rng.permutation(len(items)).tolist()
    shuffled = [items[i] for i in perm]
    return shuffled[:128], shuffled[128:160]


_BOX_RE = re.compile(r"\\boxed\{\s*([+-]?\d[\d,]*)\s*\}")


def _score_completion(text: str, target_ans: int, is_eval: bool = False) -> tuple[float, bool]:
    """Exact `\boxed{N}` verifiable math reward (`1.0` exact, `0.1` boxed wrong int on train, `0.0` unboxed)."""
    m = _BOX_RE.findall(text)
    if m:
        try:
            val = int(m[-1].replace(",", "").strip())
            if val == target_ans:
                return 1.0, True
            return (0.0 if is_eval else 0.1), True
        except ValueError:
            return 0.0, False
    return 0.0, False


def _extract_ids(enc: Any) -> list[int]:
    if isinstance(enc, dict) or hasattr(enc, "input_ids"):
        enc = enc["input_ids"]
    if hasattr(enc, "tolist"):
        enc = enc.tolist()
    return list(enc[0]) if (enc and isinstance(enc[0], (list, tuple))) else list(enc)


# ==============================================================================
# Persistent `2x H100 (TP = 2)` Rollout Sampler Worker
# ==============================================================================
def _tp2_sampler_loop(rank: int, port: int, snap_str: str, shm_in: str, shm_out: str, pipe_conn) -> None:
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import triton

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    _ensure_tml_and_model()
    import batch_invariant_ops as tml_pkg

    import fleet_invariant_ops as fio
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import MAX_ONESHOT_BYTES, NVLinkOneShotButterfly
    from fleet_invariant_ops.collectives.tp_layers import _tp_slab_bfly_gemm

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    fio.init_fleet_invariant_ops(dev)
    rnk = _make_rn_kernels()

    dist.init_process_group(backend="nccl", rank=rank, world_size=2)
    group = dist.group.WORLD
    oneshot = NVLinkOneShotButterfly(rank=rank, tp_size=2, group=group, buf_bytes=MAX_ONESHOT_BYTES)
    assert oneshot.p2p_ready

    try:
        snap = Path(snap_str)
        cfg, state_cpu = _load_qwen3_state(snap)

        D = int(cfg["hidden_size"])
        FFN = int(cfg["intermediate_size"])
        H_q = int(cfg["num_attention_heads"])
        H_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", D // H_q))
        V = int(cfg["vocab_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 1000000.0))

        H_q_loc = H_q // 2
        H_kv_loc = H_kv // 2
        gqa = H_q_loc // H_kv_loc
        q_s = (H_q * head_dim) // 2
        kv_s = (H_kv * head_dim) // 2
        ffn_s = FFN // 2

        pos_arr = np.arange(512, dtype=np.float64)[:, None]
        freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))[None, :]
        cos_gpu = torch.from_numpy(np.cos(pos_arr * freqs).astype(np.float32)).to(dev).contiguous()
        sin_gpu = torch.from_numpy(np.sin(pos_arr * freqs).astype(np.float32)).to(dev).contiguous()

        # Keep base weights for layers 24..35 so we merge LoRA identically in canonical IEEE FP32!
        base_lora_shards: dict[tuple[int, str], torch.Tensor] = {}
        sharded_layers = []
        for li, lw in enumerate(state_cpu["layers"]):
            d_lay = {
                "norm1": lw["norm1"].to(dev),
                "wq": lw["wq"][rank * q_s : (rank + 1) * q_s, :].to(dev).contiguous(),
                "wk": lw["wk"][rank * kv_s : (rank + 1) * kv_s, :].to(dev).contiguous(),
                "wv": lw["wv"][rank * kv_s : (rank + 1) * kv_s, :].to(dev).contiguous(),
                "q_norm": lw["q_norm"].to(dev),
                "k_norm": lw["k_norm"].to(dev),
                "wo": lw["wo"][:, rank * q_s : (rank + 1) * q_s].to(dev).contiguous(),
                "norm2": lw["norm2"].to(dev),
                "wgate": lw["wgate"][rank * ffn_s : (rank + 1) * ffn_s, :].to(dev).contiguous(),
                "wup": lw["wup"][rank * ffn_s : (rank + 1) * ffn_s, :].to(dev).contiguous(),
                "wdown": lw["wdown"][:, rank * ffn_s : (rank + 1) * ffn_s].to(dev).contiguous(),
            }
            if li >= LORA_START_LAYER:
                for pk in LORA_PROJS:
                    base_lora_shards[(li, pk)] = d_lay[pk].clone()
            sharded_layers.append(d_lay)

        sharded = {
            "embed": state_cpu["embed"].to(dev),
            "final_norm": state_cpu["final_norm"].to(dev),
            "lm_head": state_cpu["lm_head"].to(dev),
            "layers": sharded_layers,
        }
        del state_cpu
        torch.cuda.empty_cache()

        max_len = L_PREF + N_GEN + 8
        n_layers = len(sharded["layers"])
        k_caches = [torch.zeros((B_ROLL, max_len, H_kv_loc, head_dim), device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]
        v_caches = [torch.zeros((B_ROLL, max_len, H_kv_loc, head_dim), device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]

        def apply_lora_state(lora_dict: dict[str, torch.Tensor] | None) -> None:
            if lora_dict is None:
                return
            for li in range(LORA_START_LAYER, n_layers):
                for pk in LORA_PROJS:
                    la = lora_dict[f"{li}.{pk}.A"].to(dev, dtype=torch.float32).contiguous()
                    lb = lora_dict[f"{li}.{pk}.B"].to(dev, dtype=torch.float32).contiguous()
                    # Slice the corresponding rank shard BEFORE canonical IEEE FP32 mm so W_eff shard
                    # is 100.000% bitwise identical to slicing the full W_eff on B200 TP=1!
                    if pk == "wq":
                        lb_s, la_s = lb[rank * q_s : (rank + 1) * q_s, :].contiguous(), la
                    elif pk == "wv":
                        lb_s, la_s = lb[rank * kv_s : (rank + 1) * kv_s, :].contiguous(), la
                    elif pk == "wo":
                        lb_s, la_s = lb, la[:, rank * q_s : (rank + 1) * q_s].contiguous()
                    elif pk == "wdown":
                        lb_s, la_s = lb, la[:, rank * ffn_s : (rank + 1) * ffn_s].contiguous()
                    else:
                        raise ValueError(pk)
                    delta = fio.batch_invariant_mm(lb_s, la_s)
                    w_eff = (base_lora_shards[(li, pk)].float() + LORA_SCALE * delta).to(torch.bfloat16).contiguous()
                    sharded["layers"][li][pk] = w_eff

        def step_tp2(tok_in: torch.Tensor, pos_start: int, stack: str) -> torch.Tensor:
            B_, T_q = tok_in.shape
            M_ = B_ * T_q
            slot_ids = torch.arange(B_, device=dev, dtype=torch.int32)[:, None].expand(B_, T_q).reshape(-1).contiguous()
            pos_ids = (pos_start + torch.arange(T_q, device=dev, dtype=torch.int32))[None, :].expand(B_, T_q).reshape(-1).contiguous()
            x = F.embedding(tok_in.view(-1), sharded["embed"])

            if stack == "ours":
                for li, lw in enumerate(sharded["layers"]):
                    h = torch.empty_like(x)
                    rnk["rmsnorm"][(M_,)](x, lw["norm1"], h, x.stride(0), h.stride(0), D, eps, BLOCK_D=4096, num_warps=8)
                    q = _tp_slab_bfly_gemm(h, lw["wq"], 1, torch.bfloat16).view(M_, H_q_loc, head_dim)
                    k = _tp_slab_bfly_gemm(h, lw["wk"], 1, torch.bfloat16).view(M_, H_kv_loc, head_dim)
                    v = _tp_slab_bfly_gemm(h, lw["wv"], 1, torch.bfloat16).view(M_, H_kv_loc, head_dim)
                    qn = torch.empty_like(q.view(M_ * H_q_loc, head_dim))
                    rnk["rmsnorm"][(M_ * H_q_loc,)](q.view(M_ * H_q_loc, head_dim), lw["q_norm"], qn, head_dim, head_dim, head_dim, eps, BLOCK_D=128, num_warps=2)
                    kn = torch.empty_like(k.view(M_ * H_kv_loc, head_dim))
                    rnk["rmsnorm"][(M_ * H_kv_loc,)](k.view(M_ * H_kv_loc, head_dim), lw["k_norm"], kn, head_dim, head_dim, head_dim, eps, BLOCK_D=128, num_warps=2)
                    qr, kr = torch.empty_like(q), torch.empty_like(k)
                    rnk["rope"][(M_, H_q_loc)](qn.view(M_, H_q_loc, head_dim), cos_gpu, sin_gpu, pos_ids, qr, H_q_loc, q.stride(0), q.stride(1), cos_gpu.stride(0), HALF_D=64, num_warps=2)
                    rnk["rope"][(M_, H_kv_loc)](kn.view(M_, H_kv_loc, head_dim), cos_gpu, sin_gpu, pos_ids, kr, H_kv_loc, k.stride(0), k.stride(1), cos_gpu.stride(0), HALF_D=64, num_warps=2)
                    k_caches[li][slot_ids, pos_ids] = kr
                    v_caches[li][slot_ids, pos_ids] = v
                    attn = torch.empty_like(qr)
                    rnk["attn"][(M_, H_q_loc)](
                        qr, k_caches[li], v_caches[li], slot_ids, pos_ids, attn,
                        qr.stride(0), qr.stride(1), k_caches[li].stride(0), k_caches[li].stride(1), k_caches[li].stride(2),
                        v_caches[li].stride(0), v_caches[li].stride(1), v_caches[li].stride(2), attn.stride(0), attn.stride(1),
                        float(1.0 / math.sqrt(head_dim)), GQA_RATIO=gqa, HEAD_DIM=head_dim, BLOCK_KV=32, num_warps=4,
                    )
                    o_part = _tp_slab_bfly_gemm(attn.view(M_, H_q_loc * head_dim), lw["wo"], 4, torch.float32)
                    x = x + oneshot.allreduce(o_part, out_dtype=torch.bfloat16)
                    h2 = torch.empty_like(x)
                    rnk["rmsnorm"][(M_,)](x, lw["norm2"], h2, x.stride(0), h2.stride(0), D, eps, BLOCK_D=4096, num_warps=8)
                    gate = _tp_slab_bfly_gemm(h2, lw["wgate"], 1, torch.bfloat16)
                    up = _tp_slab_bfly_gemm(h2, lw["wup"], 1, torch.bfloat16)
                    act = torch.empty_like(gate)
                    rnk["swiglu"][(triton.cdiv(gate.numel(), 1024),)](gate.view(-1), up.view(-1), act.view(-1), gate.numel(), BLOCK_E=1024, num_warps=4)
                    d_part = _tp_slab_bfly_gemm(act, lw["wdown"], 4, torch.float32)
                    x = x + oneshot.allreduce(d_part, out_dtype=torch.bfloat16)

                x_last = x.view(B_, T_q, D)[:, -1, :].contiguous()
                xn = torch.empty_like(x_last)
                rnk["rmsnorm"][(B_,)](x_last, sharded["final_norm"], xn, x_last.stride(0), xn.stride(0), D, eps, BLOCK_D=4096, num_warps=8)
                logits = _tp_slab_bfly_gemm(xn, sharded["lm_head"], 1, torch.bfloat16)
                lp32 = torch.empty((B_, V), device=dev, dtype=torch.float32)
                rnk["lsm"][(B_,)](logits, lp32, logits.stride(0), lp32.stride(0), V, N_CHUNKS=triton.cdiv(V, 8192), CHUNK_SIZE=8192, num_warps=8)
                return lp32

            if stack == "tml":
                with tml_pkg.set_batch_invariant_mode(True):
                    for li, lw in enumerate(sharded["layers"]):
                        xf = x.float()
                        h = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["norm1"]
                        q = F.linear(h, lw["wq"]).view(M_, H_q_loc, head_dim)
                        k = F.linear(h, lw["wk"]).view(M_, H_kv_loc, head_dim)
                        v = F.linear(h, lw["wv"]).view(M_, H_kv_loc, head_dim)
                        qf = q.view(M_ * H_q_loc, head_dim).float()
                        qn = ((qf * torch.rsqrt(torch.mean(qf * qf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["q_norm"]).view(M_, H_q_loc, head_dim)
                        kf = k.view(M_ * H_kv_loc, head_dim).float()
                        kn = ((kf * torch.rsqrt(torch.mean(kf * kf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["k_norm"]).view(M_, H_kv_loc, head_dim)
                        qr, kr = torch.empty_like(q), torch.empty_like(k)
                        rnk["rope"][(M_, H_q_loc)](qn, cos_gpu, sin_gpu, pos_ids, qr, H_q_loc, qn.stride(0), qn.stride(1), cos_gpu.stride(0), HALF_D=64, num_warps=2)
                        rnk["rope"][(M_, H_kv_loc)](kn, cos_gpu, sin_gpu, pos_ids, kr, H_kv_loc, kn.stride(0), kn.stride(1), cos_gpu.stride(0), HALF_D=64, num_warps=2)
                        k_caches[li][slot_ids, pos_ids] = kr
                        v_caches[li][slot_ids, pos_ids] = v
                        attn = torch.empty_like(qr)
                        rnk["attn"][(M_, H_q_loc)](
                            qr, k_caches[li], v_caches[li], slot_ids, pos_ids, attn,
                            qr.stride(0), qr.stride(1), k_caches[li].stride(0), k_caches[li].stride(1), k_caches[li].stride(2),
                            v_caches[li].stride(0), v_caches[li].stride(1), v_caches[li].stride(2), attn.stride(0), attn.stride(1),
                            float(1.0 / math.sqrt(head_dim)), GQA_RATIO=gqa, HEAD_DIM=head_dim, BLOCK_KV=32, num_warps=4,
                        )
                        o_full = F.linear(attn.view(M_, H_q_loc * head_dim), lw["wo"])
                        dist.all_reduce(o_full, op=dist.ReduceOp.SUM, group=group)
                        x = x + o_full
                        xf2 = x.float()
                        h2 = (xf2 * torch.rsqrt(torch.mean(xf2 * xf2, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["norm2"]
                        gate = F.linear(h2, lw["wgate"])
                        up = F.linear(h2, lw["wup"])
                        act = torch.empty_like(gate)
                        rnk["swiglu"][(triton.cdiv(gate.numel(), 1024),)](gate.view(-1), up.view(-1), act.view(-1), gate.numel(), BLOCK_E=1024, num_warps=4)
                        d_full = F.linear(act, lw["wdown"])
                        dist.all_reduce(d_full, op=dist.ReduceOp.SUM, group=group)
                        x = x + d_full

                    x_last = x.view(B_, T_q, D)[:, -1, :].contiguous()
                    xf = x_last.float()
                    xn = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * sharded["final_norm"]
                    logits = F.linear(xn, sharded["lm_head"])
                    return F.log_softmax(logits.float(), dim=-1)

            # Stock (`cuBLAS + SDPA + NCCL`)
            for li, lw in enumerate(sharded["layers"]):
                h = F.rms_norm(x, (D,), lw["norm1"], eps)
                q = F.linear(h, lw["wq"]).view(B_, T_q, H_q_loc, head_dim)
                k = F.linear(h, lw["wk"]).view(B_, T_q, H_kv_loc, head_dim)
                v = F.linear(h, lw["wv"]).view(B_, T_q, H_kv_loc, head_dim)
                qn = F.rms_norm(q, (head_dim,), lw["q_norm"], eps)
                kn = F.rms_norm(k, (head_dim,), lw["k_norm"], eps)
                c, s = cos_gpu[pos_start : pos_start + T_q][None, :, None, :], sin_gpu[pos_start : pos_start + T_q][None, :, None, :]
                qr = torch.cat([(qn[..., :64].float() * c - qn[..., 64:].float() * s).to(torch.bfloat16), (qn[..., :64].float() * s + qn[..., 64:].float() * c).to(torch.bfloat16)], dim=-1)
                kr = torch.cat([(kn[..., :64].float() * c - kn[..., 64:].float() * s).to(torch.bfloat16), (kn[..., :64].float() * s + kn[..., 64:].float() * c).to(torch.bfloat16)], dim=-1)
                k_caches[li][:B_, pos_start : pos_start + T_q] = kr
                v_caches[li][:B_, pos_start : pos_start + T_q] = v
                end_kv = pos_start + T_q
                attn2 = F.scaled_dot_product_attention(
                    qr.transpose(1, 2),
                    k_caches[li][:B_, :end_kv].transpose(1, 2),
                    v_caches[li][:B_, :end_kv].transpose(1, 2),
                    is_causal=(T_q > 1),
                    enable_gqa=True,
                ).transpose(1, 2).contiguous().view(M_, H_q_loc * head_dim)
                o_full = F.linear(attn2, lw["wo"])
                dist.all_reduce(o_full, op=dist.ReduceOp.SUM, group=group)
                x = x + o_full
                h2 = F.rms_norm(x, (D,), lw["norm2"], eps)
                d_full = F.linear(F.silu(F.linear(h2, lw["wgate"])) * F.linear(h2, lw["wup"]), lw["wdown"])
                dist.all_reduce(d_full, op=dist.ReduceOp.SUM, group=group)
                x = x + d_full

            x_last = x.view(B_, T_q, D)[:, -1, :].contiguous()
            xn = F.rms_norm(x_last, (D,), sharded["final_norm"], eps)
            logits = F.linear(xn, sharded["lm_head"])
            return F.log_softmax(logits.float(), dim=-1)

        pipe_conn.send("READY")

        with torch.no_grad():
            while True:
                cmd = pipe_conn.recv()
                if cmd == "STOP":
                    break
                req = torch.load(shm_in, map_location="cpu", weights_only=False)
                stack: str = req["stack"]
                greedy: bool = bool(req.get("greedy", False))
                seed: int = int(req["seed"])
                prompts_cpu: torch.Tensor = req["prompts"]  # [B_, L_PREF]
                apply_lora_state(req.get("lora"))

                B_cur, Lp_cur = prompts_cpu.shape
                # Resize KV cache on the fly if eval batch size differs from B_ROLL
                if k_caches[0].shape[0] < B_cur:
                    for li in range(n_layers):
                        k_caches[li] = torch.zeros((B_cur, max_len, H_kv_loc, head_dim), device=dev, dtype=torch.bfloat16)
                        v_caches[li] = torch.zeros((B_cur, max_len, H_kv_loc, head_dim), device=dev, dtype=torch.bfloat16)
                for li in range(n_layers):
                    k_caches[li][:B_cur].zero_()
                    v_caches[li][:B_cur].zero_()

                prompts_gpu = prompts_cpu.to(dev)
                gen_rng = torch.Generator(device=dev)
                gen_rng.manual_seed(seed)

                lp0 = step_tp2(prompts_gpu, 0, stack)
                if rank == 0:
                    if greedy:
                        ntok = lp0.argmax(dim=-1, keepdim=True)
                    else:
                        probs0 = torch.exp(lp0).clamp_min(0.0)
                        ntok = torch.multinomial(probs0, num_samples=1, generator=gen_rng)
                else:
                    ntok = torch.empty((B_cur, 1), device=dev, dtype=torch.long)
                dist.broadcast(ntok, src=0, group=group)

                chosen_lps = [lp0.gather(-1, ntok).squeeze(-1).cpu()] if rank == 0 else []
                gen_toks = [ntok.cpu()]
                slice_steps = {0: lp0[0].cpu()} if (rank == 0 and not greedy) else {}

                for s_i in range(1, N_GEN):
                    lps = step_tp2(ntok, Lp_cur + s_i - 1, stack)
                    if rank == 0:
                        if greedy:
                            ntok = lps.argmax(dim=-1, keepdim=True)
                        else:
                            probs_s = torch.exp(lps).clamp_min(0.0)
                            ntok = torch.multinomial(probs_s, num_samples=1, generator=gen_rng)
                    dist.broadcast(ntok, src=0, group=group)
                    if rank == 0:
                        chosen_lps.append(lps.gather(-1, ntok).squeeze(-1).cpu())
                        gen_toks.append(ntok.cpu())
                        if not greedy and s_i in (25, 50, N_GEN - 1):
                            slice_steps[s_i] = lps[0].cpu()

                dist.barrier(group=group)
                if rank == 0:
                    gtoks = torch.cat(gen_toks, dim=1)  # [B_cur, N_GEN]
                    full_seq = torch.cat([prompts_cpu, gtoks], dim=1)
                    out_payload: dict[str, Any] = {"full_seq": full_seq, "gen_toks": gtoks}
                    if not greedy:
                        out_payload["chosen_lp32"] = torch.stack(chosen_lps, dim=1).contiguous()  # [B_cur, N_GEN]
                        slice_keys = sorted(slice_steps.keys())
                        out_payload["slice_steps"] = slice_keys
                        out_payload["slice_lp32"] = torch.stack([slice_steps[k] for k in slice_keys], dim=0).contiguous()
                    torch.save(out_payload, shm_out)
                dist.barrier(group=group)
                pipe_conn.send("DONE")
    finally:
        oneshot.close()
        dist.destroy_process_group()


@app.cls(gpu="H100:2", volumes={"/hf-cache": hf_vol}, timeout=7200, scaledown_window=300)
class H100TP2SamplerActor:
    arm_id: str = modal.parameter()

    @modal.enter()
    def start_workers(self) -> None:
        import torch
        import torch.multiprocessing as mp

        sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
        from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import compile_oneshot_library

        snap = _ensure_tml_and_model()
        props = torch.cuda.get_device_properties(0)
        compile_oneshot_library(arch=f"sm_{props.major}{props.minor}")

        ctx = mp.get_context("spawn")
        self._shm_in = f"/dev/shm/rlvr_{self.arm_id}_in.pt"
        self._shm_out = f"/dev/shm/rlvr_{self.arm_id}_out.pt"
        port = 29500 + (abs(hash(self.arm_id)) % 400)
        self._pipes = []
        self._procs = []
        for r in range(2):
            p_parent, p_child = ctx.Pipe()
            proc = ctx.Process(
                target=_tp2_sampler_loop,
                args=(r, port, str(snap), self._shm_in, self._shm_out, p_child),
                daemon=True,
            )
            proc.start()
            self._pipes.append(p_parent)
            self._procs.append(proc)
        for p in self._pipes:
            msg = p.recv()
            assert msg == "READY", f"Worker failed to start: {msg}"

    @modal.method()
    def sample_rollouts(self, payload_bytes: bytes) -> bytes:
        try:
            Path(self._shm_in).write_bytes(payload_bytes)
            for p in self._pipes:
                p.send("STEP")
            for p in self._pipes:
                msg = p.recv()
                assert msg == "DONE", f"Unexpected worker reply: {msg}"
            return Path(self._shm_out).read_bytes()
        except Exception as err:
            raise RuntimeError(traceback.format_exc()) from err

    @modal.exit()
    def shutdown_workers(self) -> None:
        for p in getattr(self, "_pipes", []):
            with contextlib.suppress(Exception):
                p.send("STOP")
        for proc in getattr(self, "_procs", []):
            proc.join(timeout=5)


# ==============================================================================
# `1x B200 (TP = 1)` Batched Prefill Policy Learner + 300-Step Orchestrator
# ==============================================================================
@app.function(gpu="B200", volumes={"/hf-cache": hf_vol}, timeout=7200)
def run_rlvr_arm_b200(arm_name: str) -> bytes:
    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        import triton
        from transformers import AutoTokenizer

        assert arm_name in ("stock_no_is", "stock_tis", "tml_no_is", "ours_true_onpolicy")
        stack = "ours" if arm_name == "ours_true_onpolicy" else ("tml" if arm_name == "tml_no_is" else "stock")
        use_tis = arm_name == "stock_tis"

        sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
        snap = _ensure_tml_and_model()
        import batch_invariant_ops as tml_pkg

        import fleet_invariant_ops as fio
        from fleet_invariant_ops.collectives.tp_layers import _tp_slab_bfly_gemm

        torch.cuda.set_device(0)
        dev = torch.device("cuda:0")
        fio.init_fleet_invariant_ops(dev)
        rnk = _make_rn_kernels()
        tokenizer = AutoTokenizer.from_pretrained(str(snap))
        eos_id = int(tokenizer.eos_token_id)
        nl_id = int(tokenizer.encode("\n", add_special_tokens=False)[0])

        cfg, state_cpu = _load_qwen3_state(snap)
        D = int(cfg["hidden_size"])
        H_q = int(cfg["num_attention_heads"])
        H_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", D // H_q))
        gqa = H_q // H_kv
        V = int(cfg["vocab_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 1000000.0))

        pos_arr = np.arange(512, dtype=np.float64)[:, None]
        freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))[None, :]
        cos_gpu = torch.from_numpy(np.cos(pos_arr * freqs).astype(np.float32)).to(dev).contiguous()
        sin_gpu = torch.from_numpy(np.sin(pos_arr * freqs).astype(np.float32)).to(dev).contiguous()

        gpu_state = {
            "embed": state_cpu["embed"].to(dev),
            "final_norm": state_cpu["final_norm"].to(dev),
            "lm_head": state_cpu["lm_head"].to(dev),
            "layers": [{k: v.to(dev) for k, v in lw.items()} for lw in state_cpu["layers"]],
        }
        del state_cpu
        torch.cuda.empty_cache()

        n_layers = len(gpu_state["layers"])

        # Differentiable wrappers whose forward passes execute our EXACT bit-invariant RN kernels!
        class _CanonMM32Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, b_mat: torch.Tensor, a_mat: torch.Tensor) -> torch.Tensor:
                bc = b_mat.detach().contiguous()
                ac = a_mat.detach().contiguous()
                ctx.save_for_backward(bc, ac)
                return fio.batch_invariant_mm(bc, ac)

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                b_mat, a_mat = ctx.saved_tensors
                go = grad_out.float().contiguous()
                gb = torch.mm(go, a_mat.t()) if ctx.needs_input_grad[0] else None
                ga = torch.mm(b_mat.t(), go) if ctx.needs_input_grad[1] else None
                return gb, ga

        class _RMSNormRNFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps_val: float, block_d: int, nw: int) -> torch.Tensor:
                xd = x.detach().contiguous()
                wd = w.detach().contiguous()
                M_r, D_r = xd.shape
                out = torch.empty_like(xd)
                rnk["rmsnorm"][(M_r,)](xd, wd, out, xd.stride(0), out.stride(0), D_r, eps_val, BLOCK_D=block_d, num_warps=nw)
                ctx.save_for_backward(xd, wd)
                ctx.eps_val = eps_val
                return out

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                x, w = ctx.saved_tensors
                xf = x.float()
                wf = w.float()
                dy = grad_out.float() * wf
                inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + ctx.eps_val)
                dx = inv_rms * (dy - xf * (inv_rms.pow(2) * (dy * xf).mean(dim=-1, keepdim=True)))
                return dx.to(x.dtype), None, None, None, None

        class _SlabLinearRNFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x: torch.Tensor, w_eff: torch.Tensor, n_slabs: int) -> torch.Tensor:
                xc = x.detach().contiguous()
                wc = w_eff.detach().contiguous()
                ctx.save_for_backward(xc, wc)
                return _tp_slab_bfly_gemm(xc, wc, n_slabs, torch.bfloat16)

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                x, w = ctx.saved_tensors
                go = grad_out.contiguous()
                dx = torch.mm(go, w) if ctx.needs_input_grad[0] else None
                dw = torch.mm(go.t(), x) if ctx.needs_input_grad[1] else None
                return dx, dw, None

        class _RoPERNFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x: torch.Tensor, pos_ids: torch.Tensor, H_cnt: int) -> torch.Tensor:
                M_r = x.shape[0]
                out = torch.empty_like(x)
                rnk["rope"][(M_r, H_cnt)](
                    x, cos_gpu, sin_gpu, pos_ids, out, H_cnt, x.stride(0), x.stride(1), cos_gpu.stride(0), HALF_D=64, num_warps=2
                )
                ctx.save_for_backward(pos_ids)
                return out

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                (pos_ids,) = ctx.saved_tensors
                c = cos_gpu[pos_ids][:, None, :]
                s = sin_gpu[pos_ids][:, None, :]
                dy0 = grad_out[..., :64].float()
                dy1 = grad_out[..., 64:].float()
                dx0 = (dy0 * c + dy1 * s).to(grad_out.dtype)
                dx1 = (-dy0 * s + dy1 * c).to(grad_out.dtype)
                return torch.cat([dx0, dx1], dim=-1), None, None

        class _SwiGLURNFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
                gc = gate.contiguous()
                uc = up.contiguous()
                out = torch.empty_like(gc)
                rnk["swiglu"][(triton.cdiv(gc.numel(), 1024),)](gc.view(-1), uc.view(-1), out.view(-1), gc.numel(), BLOCK_E=1024, num_warps=4)
                ctx.save_for_backward(gc, uc)
                return out

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                gate, up = ctx.saved_tensors
                gf = gate.float()
                uf = up.float()
                go = grad_out.float()
                sig = torch.sigmoid(gf)
                silu_g = gf * sig
                dup = (go * silu_g).to(up.dtype)
                dgate = (go * uf * sig * (1.0 + gf * (1.0 - sig))).to(gate.dtype)
                return dgate, dup

        class _CausalAttnRNFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, qr: torch.Tensor, kr: torch.Tensor, vr: torch.Tensor, B_mb: int, T_in: int) -> torch.Tensor:
                M_r = B_mb * T_in
                slot_ids = torch.arange(B_mb, device=qr.device, dtype=torch.int32)[:, None].expand(B_mb, T_in).reshape(-1).contiguous()
                pos_ids = torch.arange(T_in, device=qr.device, dtype=torch.int32)[None, :].expand(B_mb, T_in).reshape(-1).contiguous()
                k_buf = kr.view(B_mb, T_in, H_kv, head_dim).contiguous()
                v_buf = vr.view(B_mb, T_in, H_kv, head_dim).contiguous()
                out = torch.empty_like(qr)
                rnk["attn"][(M_r, H_q)](
                    qr, k_buf, v_buf, slot_ids, pos_ids, out,
                    qr.stride(0), qr.stride(1), k_buf.stride(0), k_buf.stride(1), k_buf.stride(2),
                    v_buf.stride(0), v_buf.stride(1), v_buf.stride(2), out.stride(0), out.stride(1),
                    float(1.0 / math.sqrt(head_dim)), GQA_RATIO=gqa, HEAD_DIM=head_dim, BLOCK_KV=32, num_warps=4,
                )
                ctx.save_for_backward(qr, k_buf, v_buf)
                ctx.B_mb = B_mb
                ctx.T_in = T_in
                return out

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                qr, k_buf, v_buf = ctx.saved_tensors
                B_mb, T_in = ctx.B_mb, ctx.T_in
                scale = float(1.0 / math.sqrt(head_dim))
                # Exact causal GQA attention backward on [B_mb, H_q, T_in, T_in] (only ~38 MB in FP32!)
                q4 = qr.view(B_mb, T_in, H_q, head_dim).permute(0, 2, 1, 3).float()
                k4 = k_buf.permute(0, 2, 1, 3).repeat_interleave(gqa, dim=1).float()
                v4 = v_buf.permute(0, 2, 1, 3).repeat_interleave(gqa, dim=1).float()
                do4 = grad_out.view(B_mb, T_in, H_q, head_dim).permute(0, 2, 1, 3).float()

                scores = torch.matmul(q4, k4.transpose(-1, -2)) * scale
                causal = torch.triu(torch.ones((T_in, T_in), device=qr.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal[None, None, :, :], -float("inf"))
                p = torch.softmax(scores, dim=-1)
                dv_rep = torch.matmul(p.transpose(-1, -2), do4)
                dp = torch.matmul(do4, v4.transpose(-1, -2))
                ds = p * (dp - (dp * p).sum(dim=-1, keepdim=True)) * scale
                dq4 = torch.matmul(ds, k4)
                dk_rep = torch.matmul(ds.transpose(-1, -2), q4)

                dk4 = dk_rep.view(B_mb, H_kv, gqa, T_in, head_dim).sum(dim=2)
                dv4 = dv_rep.view(B_mb, H_kv, gqa, T_in, head_dim).sum(dim=2)

                dqr = dq4.permute(0, 2, 1, 3).contiguous().view(B_mb * T_in, H_q, head_dim).to(qr.dtype)
                dkr = dk4.permute(0, 2, 1, 3).contiguous().view(B_mb * T_in, H_kv, head_dim).to(qr.dtype)
                dvr = dv4.permute(0, 2, 1, 3).contiguous().view(B_mb * T_in, H_kv, head_dim).to(qr.dtype)
                return dqr, dkr, dvr, None, None

        # Initialize identical LoRA weights (seeded identically across all 4 arms!)
        init_rng = torch.Generator(device=dev)
        init_rng.manual_seed(20261129)
        lora_params: dict[str, torch.nn.Parameter] = {}
        for li in range(LORA_START_LAYER, n_layers):
            lw = gpu_state["layers"][li]
            for pk in LORA_PROJS:
                out_d, in_d = lw[pk].shape
                std_a = 1.0 / math.sqrt(in_d)
                a_init = (torch.randn((LORA_RANK, in_d), generator=init_rng, device=dev, dtype=torch.float32) * std_a).contiguous()
                b_init = torch.zeros((out_d, LORA_RANK), device=dev, dtype=torch.float32).contiguous()
                lora_params[f"{li}.{pk}.A"] = torch.nn.Parameter(a_init)
                lora_params[f"{li}.{pk}.B"] = torch.nn.Parameter(b_init)

        optimizer = torch.optim.AdamW(list(lora_params.values()), lr=2.5e-4, betas=(0.9, 0.95), weight_decay=0.0)

        def serialize_lora_if_nonzero(step_idx: int) -> dict[str, torch.Tensor] | None:
            if step_idx == 0:
                return None  # B = 0 at step 0, so delta == 0 identically!
            return {k: p.detach().cpu() for k, p in lora_params.items()}

        def get_layer_weights(li: int, with_grad: bool) -> dict[str, torch.Tensor]:
            lw = gpu_state["layers"][li]
            if li < LORA_START_LAYER:
                return lw
            out = dict(lw)
            for pk in LORA_PROJS:
                pa = lora_params[f"{li}.{pk}.A"]
                pb = lora_params[f"{li}.{pk}.B"]
                if with_grad:
                    delta = _CanonMM32Fn.apply(pb, pa)
                    out[pk] = (lw[pk].float() + LORA_SCALE * delta).to(torch.bfloat16)
                else:
                    with torch.no_grad():
                        delta = fio.batch_invariant_mm(pb.contiguous(), pa.contiguous())
                        out[pk] = (lw[pk].float() + LORA_SCALE * delta).to(torch.bfloat16)
            return out

        def run_layer_range(x_in: torch.Tensor, B_mb: int, T_in: int, l_start: int, l_end: int, with_grad: bool) -> torch.Tensor:
            M_r = B_mb * T_in
            pos_ids = torch.arange(T_in, device=dev, dtype=torch.int32)[None, :].expand(B_mb, T_in).reshape(-1).contiguous()
            x = x_in

            if stack == "ours":
                for li in range(l_start, l_end):
                    lw = get_layer_weights(li, with_grad)
                    h = _RMSNormRNFn.apply(x, lw["norm1"], eps, 4096, 8)
                    q = _SlabLinearRNFn.apply(h, lw["wq"], 1).view(M_r, H_q, head_dim)
                    k = _SlabLinearRNFn.apply(h, lw["wk"], 1).view(M_r, H_kv, head_dim)
                    v = _SlabLinearRNFn.apply(h, lw["wv"], 1).view(M_r, H_kv, head_dim)
                    qn = _RMSNormRNFn.apply(q.view(M_r * H_q, head_dim), lw["q_norm"], eps, 128, 2).view(M_r, H_q, head_dim)
                    kn = _RMSNormRNFn.apply(k.view(M_r * H_kv, head_dim), lw["k_norm"], eps, 128, 2).view(M_r, H_kv, head_dim)
                    qr = _RoPERNFn.apply(qn, pos_ids, H_q)
                    kr = _RoPERNFn.apply(kn, pos_ids, H_kv)
                    attn = _CausalAttnRNFn.apply(qr, kr, v, B_mb, T_in)
                    o_out = _SlabLinearRNFn.apply(attn.view(M_r, H_q * head_dim), lw["wo"], 8)
                    x = x + o_out
                    h2 = _RMSNormRNFn.apply(x, lw["norm2"], eps, 4096, 8)
                    gate = _SlabLinearRNFn.apply(h2, lw["wgate"], 1)
                    up = _SlabLinearRNFn.apply(h2, lw["wup"], 1)
                    act = _SwiGLURNFn.apply(gate, up)
                    d_out = _SlabLinearRNFn.apply(act, lw["wdown"], 8)
                    x = x + d_out
                return x

            if stack == "tml":
                with tml_pkg.set_batch_invariant_mode(True):
                    for li in range(l_start, l_end):
                        lw = get_layer_weights(li, with_grad)
                        xf = x.float()
                        h = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["norm1"]
                        q = F.linear(h, lw["wq"]).view(M_r, H_q, head_dim)
                        k = F.linear(h, lw["wk"]).view(M_r, H_kv, head_dim)
                        v = F.linear(h, lw["wv"]).view(M_r, H_kv, head_dim)
                        qf = q.view(M_r * H_q, head_dim).float()
                        qn = ((qf * torch.rsqrt(torch.mean(qf * qf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["q_norm"]).view(M_r, H_q, head_dim)
                        kf = k.view(M_r * H_kv, head_dim).float()
                        kn = ((kf * torch.rsqrt(torch.mean(kf * kf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["k_norm"]).view(M_r, H_kv, head_dim)
                        qr = _RoPERNFn.apply(qn, pos_ids, H_q)
                        kr = _RoPERNFn.apply(kn, pos_ids, H_kv)
                        attn = _CausalAttnRNFn.apply(qr, kr, v, B_mb, T_in)
                        x = x + F.linear(attn.view(M_r, H_q * head_dim), lw["wo"])
                        xf2 = x.float()
                        h2 = (xf2 * torch.rsqrt(torch.mean(xf2 * xf2, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * lw["norm2"]
                        act = _SwiGLURNFn.apply(F.linear(h2, lw["wgate"]), F.linear(h2, lw["wup"]))
                        x = x + F.linear(act, lw["wdown"])
                return x

            # Stock
            c = cos_gpu[:T_in][None, :, None, :]
            s = sin_gpu[:T_in][None, :, None, :]
            for li in range(l_start, l_end):
                lw = get_layer_weights(li, with_grad)
                h = F.rms_norm(x, (D,), lw["norm1"], eps)
                q = F.linear(h, lw["wq"]).view(B_mb, T_in, H_q, head_dim)
                k = F.linear(h, lw["wk"]).view(B_mb, T_in, H_kv, head_dim)
                v = F.linear(h, lw["wv"]).view(B_mb, T_in, H_kv, head_dim)
                qn = F.rms_norm(q, (head_dim,), lw["q_norm"], eps)
                kn = F.rms_norm(k, (head_dim,), lw["k_norm"], eps)
                qr = torch.cat([(qn[..., :64].float() * c - qn[..., 64:].float() * s).to(torch.bfloat16), (qn[..., :64].float() * s + qn[..., 64:].float() * c).to(torch.bfloat16)], dim=-1)
                kr = torch.cat([(kn[..., :64].float() * c - kn[..., 64:].float() * s).to(torch.bfloat16), (kn[..., :64].float() * s + kn[..., 64:].float() * c).to(torch.bfloat16)], dim=-1)
                attn2 = F.scaled_dot_product_attention(
                    qr.transpose(1, 2), kr.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
                ).transpose(1, 2).contiguous().view(M_r, H_q * head_dim)
                x = x + F.linear(attn2, lw["wo"])
                h2 = F.rms_norm(x, (D,), lw["norm2"], eps)
                x = x + F.linear(F.silu(F.linear(h2, lw["wgate"])) * F.linear(h2, lw["wup"]), lw["wdown"])
            return x

        train_set, eval_set = _build_verifiable_math_dataset()

        sys_msg = "Write 1-2 short calculation lines only (no headings or prose) and end with \\boxed{integer}."
        work_prefix = tokenizer.encode("Calc: ", add_special_tokens=False)

        def encode_padded_batch(problems: list[dict[str, Any]]) -> torch.Tensor:
            rows = []
            for item in problems:
                ids = _extract_ids(
                    tokenizer.apply_chat_template(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": item["prompt"]}],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                ) + list(work_prefix)
                assert len(ids) <= L_PREF, f"Prompt len {len(ids)} exceeds L_PREF={L_PREF}"
                ids = [nl_id] * (L_PREF - len(ids)) + ids
                rows.append(ids)
            return torch.tensor(rows, dtype=torch.long)

        eval_prompts_cpu = encode_padded_batch(eval_set)  # [32, L_PREF]
        sampler = H100TP2SamplerActor(arm_id=arm_name)

        def run_eval(step_idx: int) -> float:
            buf = io.BytesIO()
            torch.save(
                {"stack": stack, "greedy": True, "seed": 999999 + step_idx, "prompts": eval_prompts_cpu, "lora": serialize_lora_if_nonzero(step_idx)},
                buf,
            )
            resp = torch.load(io.BytesIO(sampler.sample_rollouts.remote(buf.getvalue())), map_location="cpu", weights_only=False)
            gtoks = resp["gen_toks"].tolist()
            correct = 0
            for seq_ids, item in zip(gtoks, eval_set, strict=True):
                if eos_id in seq_ids:
                    seq_ids = seq_ids[: seq_ids.index(eos_id)]
                txt = tokenizer.decode(seq_ids, skip_special_tokens=True)
                r, _ = _score_completion(txt, item["answer"], is_eval=True)
                correct += int(r > 0.5)
            return correct / len(eval_set)

        step_logs: list[dict[str, Any]] = []
        eval_logs: list[dict[str, Any]] = []
        ckpt_path = Path(f"/hf-cache/rlvr_300steps_{arm_name}.json")

        data_rng = np.random.default_rng(20261129)
        t_arm0 = time.perf_counter()

        # Initial step-0 held-out eval
        eval0 = run_eval(0)
        eval_logs.append({"step": 0, "eval_pass_at_1": round(eval0, 4)})
        print(f"[{arm_name}] Step 0 initial held-out eval pass@1 = {eval0:.3f}", flush=True)

        for step in range(N_STEPS):
            t_s0 = time.perf_counter()
            chosen_idxs = data_rng.choice(len(train_set), size=B_PROMPTS, replace=False).tolist()
            batch_probs = [train_set[idx] for idx in chosen_idxs for _ in range(G_GROUP)]  # [64]
            prompts_cpu = encode_padded_batch(batch_probs)  # [64, L_PREF]

            # 1. Rollout on 2x H100 (TP = 2)
            req_buf = io.BytesIO()
            torch.save(
                {
                    "stack": stack,
                    "greedy": False,
                    "seed": 100000 + step,
                    "prompts": prompts_cpu,
                    "lora": serialize_lora_if_nonzero(step),
                },
                req_buf,
            )
            roll = torch.load(
                io.BytesIO(sampler.sample_rollouts.remote(req_buf.getvalue())),
                map_location="cpu",
                weights_only=False,
            )
            full_seq_cpu: torch.Tensor = roll["full_seq"]         # [64, L_PREF + N_GEN]
            gtoks_cpu: torch.Tensor = roll["gen_toks"]            # [64, N_GEN]
            samp_chosen_cpu: torch.Tensor = roll["chosen_lp32"]   # [64, N_GEN]
            slice_steps: list[int] = roll["slice_steps"]          # [4]
            samp_slice_cpu: torch.Tensor = roll["slice_lp32"]     # [4, V]

            # 2. Score verifiable math rewards & build post-EOS token mask
            rewards_list = []
            boxed_list = []
            tok_mask_cpu = torch.zeros((B_ROLL, N_GEN), dtype=torch.float32)
            gtoks_py = gtoks_cpu.tolist()
            for bi, (seq_ids, item) in enumerate(zip(gtoks_py, batch_probs, strict=True)):
                if eos_id in seq_ids:
                    valid_len = seq_ids.index(eos_id) + 1
                    txt_ids = seq_ids[: valid_len - 1]
                else:
                    valid_len = N_GEN
                    txt_ids = seq_ids
                tok_mask_cpu[bi, :valid_len] = 1.0
                txt = tokenizer.decode(txt_ids, skip_special_tokens=True)
                rew, has_box = _score_completion(txt, item["answer"])
                rewards_list.append(rew)
                boxed_list.append(has_box)

            rewards_t = torch.tensor(rewards_list, dtype=torch.float32).view(B_PROMPTS, G_GROUP)
            grp_mean = rewards_t.mean(dim=-1, keepdim=True)
            grp_std = rewards_t.std(dim=-1, keepdim=True, unbiased=False)
            adv_t = torch.where(grp_std > 1e-5, (rewards_t - grp_mean) / (grp_std + 1e-4), torch.zeros_like(rewards_t)).view(B_ROLL, 1)

            # 3. Single-pass batched prefill + backward on 1x B200 (TP = 1) in 4 microbatches of 16 sequences
            optimizer.zero_grad(set_to_none=True)
            full_seq_gpu = full_seq_cpu.to(dev)
            inp_all = full_seq_gpu[:, :-1].contiguous()           # [64, T_in]
            T_in = inp_all.shape[1]
            gtoks_gpu = gtoks_cpu.to(dev)                         # [64, N_GEN]
            samp_chosen_gpu = samp_chosen_cpu.to(dev)             # [64, N_GEN]
            tok_mask_gpu = tok_mask_cpu.to(dev)                   # [64, N_GEN]
            adv_gpu = adv_t.to(dev)                               # [64, 1]
            total_valid_toks = float(tok_mask_gpu.sum().clamp_min(1.0).item())

            learner_chosen_all = []
            learner_slice0 = None

            B_mb = 16
            for mb_start in range(0, B_ROLL, B_mb):
                mb_end = mb_start + B_mb
                inp_mb = inp_all[mb_start:mb_end]
                with torch.no_grad():
                    x0 = F.embedding(inp_mb.view(-1), gpu_state["embed"])
                    x_mid = run_layer_range(x0, B_mb, T_in, 0, LORA_START_LAYER, with_grad=False)
                x_in_grad = x_mid.detach().requires_grad_(True)
                x_top = run_layer_range(x_in_grad, B_mb, T_in, LORA_START_LAYER, n_layers, with_grad=True)

                # Slice decision positions [L_PREF - 1 .. L_PREF - 1 + N_GEN - 1]
                x_gen = x_top.view(B_mb, T_in, D)[:, L_PREF - 1 : L_PREF - 1 + N_GEN, :].contiguous().view(B_mb * N_GEN, D)
                M_g = B_mb * N_GEN
                gt_flat = gtoks_gpu[mb_start:mb_end].reshape(-1, 1)
                sc_flat = samp_chosen_gpu[mb_start:mb_end].reshape(-1)
                mk_flat = tok_mask_gpu[mb_start:mb_end].reshape(-1)
                av_flat = adv_gpu[mb_start:mb_end].expand(B_mb, N_GEN).reshape(-1)

                if stack == "ours":
                    xn = _RMSNormRNFn.apply(x_gen, gpu_state["final_norm"], eps, 4096, 8)
                    logits = _SlabLinearRNFn.apply(xn, gpu_state["lm_head"], 1)
                    with torch.no_grad():
                        lp32 = torch.empty((M_g, V), device=dev, dtype=torch.float32)
                        rnk["lsm"][(M_g,)](logits, lp32, logits.stride(0), lp32.stride(0), V, N_CHUNKS=triton.cdiv(V, 8192), CHUNK_SIZE=8192, num_warps=8)
                        lc_flat = lp32.gather(-1, gt_flat).squeeze(-1)
                        learner_chosen_all.append(lc_flat.view(B_mb, N_GEN).detach())
                        if mb_start == 0:
                            learner_slice0 = lp32[slice_steps].detach().clone()
                        # Analytical backward of `loss = - sum_t (coeff_t * log_softmax(logits)[t, y_t]) / total_valid_toks`:
                        # dL / d(logits[t, v]) = (coeff_t / total_valid_toks) * (exp(lp32[t, v]) - 1[v == y_t])
                        coeff = (av_flat * mk_flat) / total_valid_toks
                        d_logits = torch.exp(lp32)
                        d_logits.scatter_add_(-1, gt_flat, -torch.ones_like(gt_flat, dtype=torch.float32))
                        d_logits.mul_(coeff[:, None])
                        d_logits_bf16 = d_logits.to(torch.bfloat16)
                        del lp32, d_logits
                    logits.backward(d_logits_bf16)
                elif stack == "tml":
                    with tml_pkg.set_batch_invariant_mode(True):
                        xf = x_gen.float()
                        xn = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(torch.bfloat16) * gpu_state["final_norm"]
                        logits = F.linear(xn, gpu_state["lm_head"])
                        lp32 = F.log_softmax(logits.float(), dim=-1)
                        lc_flat = lp32.gather(-1, gt_flat).squeeze(-1)
                        learner_chosen_all.append(lc_flat.view(B_mb, N_GEN).detach())
                        if mb_start == 0:
                            learner_slice0 = lp32[slice_steps].detach().clone()
                        loss_mb = -(av_flat * mk_flat * lc_flat).sum() / total_valid_toks
                        loss_mb.backward()
                else:
                    xn = F.rms_norm(x_gen, (D,), gpu_state["final_norm"], eps)
                    logits = F.linear(xn, gpu_state["lm_head"])
                    lp32 = F.log_softmax(logits.float(), dim=-1)
                    lc_flat = lp32.gather(-1, gt_flat).squeeze(-1)
                    learner_chosen_all.append(lc_flat.view(B_mb, N_GEN).detach())
                    if mb_start == 0:
                        learner_slice0 = lp32[slice_steps].detach().clone()
                    if use_tis:
                        # Lambert §6.3.4.1 Eq. 73 / Yao et al. 2025: Truncated Importance Sampling (`C = 2.0`)
                        tis_w = torch.exp((lc_flat.detach() - sc_flat).clamp(-10.0, 10.0)).clamp(max=2.0)
                        loss_mb = -(av_flat * mk_flat * tis_w * lc_flat).sum() / total_valid_toks
                    else:
                        loss_mb = -(av_flat * mk_flat * lc_flat).sum() / total_valid_toks
                    loss_mb.backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(list(lora_params.values()), max_norm=1.0).item())
            optimizer.step()

            # 4. Exact Sampler vs. Learner Diagnostics BEFORE weight update took effect!
            with torch.no_grad():
                learn_chosen = torch.cat(learner_chosen_all, dim=0)  # [64, N_GEN]
                samp_slice_gpu = samp_slice_cpu.to(dev)              # [4, V]
                assert learner_slice0 is not None
                p_s = torch.exp(samp_slice_gpu)
                kl_per_pos = (p_s * (samp_slice_gpu - learner_slice0)).sum(dim=-1)
                slice_flips = int((samp_slice_gpu.view(torch.uint32) != learner_slice0.view(torch.uint32)).sum().item())
                chosen_flips = int((samp_chosen_gpu.view(torch.uint32) != learn_chosen.view(torch.uint32)).sum().item())

                log_diff_tok = (learn_chosen - samp_chosen_gpu) * tok_mask_gpu
                tok_is = torch.exp(log_diff_tok.clamp(-10.0, 10.0))
                seq_log_diff = log_diff_tok.sum(dim=-1)
                seq_is = torch.exp(seq_log_diff.clamp(-10.0, 10.0))

                mean_kl = float(kl_per_pos.mean().item())
                max_kl = float(kl_per_pos.max().item())
                max_tok_is_err = float((tok_is - 1.0).abs().max().item())
                mean_seq_is_err = float((seq_is - 1.0).abs().mean().item())
                max_seq_is_err = float((seq_is - 1.0).abs().max().item())

                if arm_name == "ours_true_onpolicy":
                    assert chosen_flips == 0 and slice_flips == 0, (
                        f"Step {step} parity violation on ours: chosen_flips={chosen_flips}, slice_flips={slice_flips}"
                    )

            mean_rew = float(rewards_t.mean().item())
            boxed_rate = sum(1 for b in boxed_list if b) / len(boxed_list)
            step_s = time.perf_counter() - t_s0

            rec = {
                "step": step,
                "mean_reward": round(mean_rew, 4),
                "boxed_format_rate": round(boxed_rate, 4),
                "mean_kl_sampler_learner": mean_kl,
                "max_kl_sampler_learner": max_kl,
                "chosen_token_fp32_bit_flips": chosen_flips,
                "total_rollout_tokens": B_ROLL * N_GEN,
                "slice_4x151936_fp32_bit_flips": slice_flips,
                "max_abs_token_is_err": max_tok_is_err,
                "mean_abs_seq_is_err": mean_seq_is_err,
                "max_abs_seq_is_err": max_seq_is_err,
                "grad_norm": round(grad_norm, 4),
                "step_wall_s": round(step_s, 3),
            }
            step_logs.append(rec)

            if step % 10 == 0 or step == N_STEPS - 1:
                print(
                    f"[{arm_name:18s} step {step:3d}/{N_STEPS}] reward={mean_rew:.3f} | "
                    f"KL={mean_kl:.3e} | chosen_flips={chosen_flips}/{B_ROLL*N_GEN} | "
                    f"max_seq_IS_err={max_seq_is_err:.3e} | {step_s:.2f}s",
                    flush=True,
                )

            if (step + 1) % 25 == 0:
                ev = run_eval(step + 1)
                eval_logs.append({"step": step + 1, "eval_pass_at_1": round(ev, 4)})
                print(f"[{arm_name:18s} EVAL @ {step+1:3d}] held-out pass@1 = {ev:.3f}", flush=True)
                ckpt_path.write_text(
                    json.dumps({"arm": arm_name, "steps_completed": step + 1, "eval_logs": eval_logs, "step_logs": step_logs}),
                    encoding="utf-8",
                )
                hf_vol.commit()

        total_wall_s = time.perf_counter() - t_arm0
        summary = {
            "arm": arm_name,
            "stack": stack,
            "use_tis": use_tis,
            "num_steps": N_STEPS,
            "rollouts_per_step": B_ROLL,
            "total_rollouts": N_STEPS * B_ROLL,
            "total_wall_seconds": round(total_wall_s, 2),
            "initial_eval_pass_at_1": eval_logs[0]["eval_pass_at_1"],
            "final_eval_pass_at_1": eval_logs[-1]["eval_pass_at_1"],
            "peak_eval_pass_at_1": max(x["eval_pass_at_1"] for x in eval_logs),
            "first_25_mean_reward": round(float(np.mean([x["mean_reward"] for x in step_logs[:25]])), 4),
            "last_25_mean_reward": round(float(np.mean([x["mean_reward"] for x in step_logs[-25:]])), 4),
            "mean_kl_across_300_steps": float(np.mean([x["mean_kl_sampler_learner"] for x in step_logs])),
            "max_kl_across_300_steps": float(np.max([x["max_kl_sampler_learner"] for x in step_logs])),
            "total_chosen_token_bit_flips_across_300_steps": int(sum(x["chosen_token_fp32_bit_flips"] for x in step_logs)),
            "total_rollout_tokens_across_300_steps": N_STEPS * B_ROLL * N_GEN,
            "mean_seq_is_err_across_300_steps": float(np.mean([x["mean_abs_seq_is_err"] for x in step_logs])),
            "max_seq_is_err_across_300_steps": float(np.max([x["max_abs_seq_is_err"] for x in step_logs])),
            "eval_curve": eval_logs,
            "step_curve": step_logs,
        }
        ckpt_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        hf_vol.commit()
        return json.dumps(summary).encode("utf-8")
    except Exception as err:
        raise RuntimeError(traceback.format_exc()) from err


@app.function(volumes={"/hf-cache": hf_vol}, timeout=120)
def fetch_saved_arms() -> bytes:
    hf_vol.reload()
    found = {}
    for arm in ("ours_true_onpolicy", "tml_no_is", "stock_no_is", "stock_tis"):
        p = Path(f"/hf-cache/rlvr_300steps_{arm}.json")
        if p.exists():
            found[arm] = json.loads(p.read_text(encoding="utf-8"))
    return json.dumps(found).encode("utf-8")


@app.local_entrypoint()
def main(arms_csv: str = "all") -> None:
    t0 = time.perf_counter()
    if arms_csv == "fetch_only":
        arms = []
    elif arms_csv == "all":
        arms = ["ours_true_onpolicy", "tml_no_is", "stock_no_is", "stock_tis"]
    else:
        arms = [x.strip() for x in arms_csv.split(",") if x.strip()]

    results_by_arm = {}
    if arms:
        print(f"Spawning 300-step (19,200-rollout) Cross-Fleet RLVR arms in parallel: {arms}", flush=True)
        handles = {arm: run_rlvr_arm_b200.spawn(arm) for arm in arms}
        for arm in arms:
            res = json.loads(handles[arm].get().decode("utf-8"))
            results_by_arm[arm] = res
            print(
                f"\n=== FINISHED {arm} ({res['total_wall_seconds']:.1f}s) ===\n"
                f"  Eval pass@1: {res['initial_eval_pass_at_1']:.3f} -> {res['final_eval_pass_at_1']:.3f} (peak {res['peak_eval_pass_at_1']:.3f})\n"
                f"  Train reward (first 25 -> last 25): {res['first_25_mean_reward']:.3f} -> {res['last_25_mean_reward']:.3f}\n"
                f"  Mean KL: {res['mean_kl_across_300_steps']:.3e} | Total bit flips: {res['total_chosen_token_bit_flips_across_300_steps']:,} / {res['total_rollout_tokens_across_300_steps']:,}\n"
                f"  Mean/Max trajectory IS error: {res['mean_seq_is_err_across_300_steps']:.3e} / {res['max_seq_is_err_across_300_steps']:.3e}",
                flush=True,
            )

    # Also pull any completed sibling arms persisted in `/hf-cache/rlvr_300steps_*.json`!
    saved = json.loads(fetch_saved_arms.remote().decode("utf-8"))
    for k, v in saved.items():
        if k not in results_by_arm and v.get("num_steps") == N_STEPS:
            results_by_arm[k] = v

    report = {
        "experiment": "300-Step Disaggregated Cross-Fleet On-Policy RLVR (Horace He Extension)",
        "model": MODEL_ID,
        "sampler_hardware": "2x NVIDIA H100 (sm_90, TP=2 autoregressive decode, B=64)",
        "learner_hardware": "1x NVIDIA B200 (sm_100a, TP=1 batched prefill, LoRA rank=16 layers 24..35)",
        "num_steps": N_STEPS,
        "rollouts_per_step": B_ROLL,
        "rollouts_per_arm": N_STEPS * B_ROLL,
        "total_rollouts_all_arms": 4 * N_STEPS * B_ROLL,
        "max_new_tokens": N_GEN,
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "arms": results_by_arm,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "crossfleet_rlvr_300steps_qwen3_8b.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({list(results_by_arm.keys())}) in {time.perf_counter() - t0:.1f}s!", flush=True)
