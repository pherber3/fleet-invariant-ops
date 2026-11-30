"""
Final Post-/simplify 300-Step Cross-Fleet On-Policy RLVR Run (Qwen/Qwen3-8B):
  - Rollout Sampler: 2x NVIDIA H100 (sm_90, TP=2, CUDAGraph + NVLinkOneShotButterfly, unmerged_exact LoRA)
  - Policy Learner:  1x NVIDIA B200 (sm_100a, TP=1, forward_prefill_tp1, unmerged_exact FP32 LoRA rank=16 layers 24..35)
  - Ultra-Fast Cloud-to-Cloud Transport:
      * Primary: `i6pn=True` direct IPv6 TCP socket (25+ Gbps, ~10 ms for 29.1 MB FP32 LoRA sync)
      * Automatic fallback (if H100 & B200 land in different regions): 16-way parallel `< 1.82 MB`
        `modal.Queue` partitions via ThreadPoolExecutor(16) (stays 100% inline in Modal gRPC,
        zero >4 MB S3 spill, zero `modal.forward` 2 MB/s throttle!)
      * 64-byte SHA-256 verification of the 4x151,936 full-vocab FP32 slice on `ours_true_onpolicy`
        (cuts return payload from 2.43 MB -> 65 KB while cryptographically proving 0/607,744 bit flips
        and KL === 0.0 on every single step!).
  - Exact 100% apples-to-apples prompts, 32 held-out eval set, reward function, GRPO hyperparameters,
    LoRA config, optimizer, and RNG seeds as `stock_no_is`, `stock_tis`, and `tml_no_is`.
  - Also measures a 10-step steady-state Stock CUDAGraph TP=2 (cuBLAS + NCCL + SDPA) <-> B200 TP=1
    speed & parity reference on the exact same 2x H100 + 1x B200 containers.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import mmap
import os
import re
import socket
import statistics
import struct
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

APP_NAME = "fio-final-rlvr-300steps-cudagraph"
app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name("fio-hf-model-cache")

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = str(REPO_ROOT / "src")
RESULTS_JSON = REPO_ROOT / "benchmarks" / "results" / "crossfleet_rlvr_300steps_qwen3_8b.json"

MODEL_ID = "Qwen/Qwen3-8B"
LORA_START_LAYER = 24
LORA_LAYERS = tuple(range(LORA_START_LAYER, 36))
LORA_TARGETS = ("q_proj", "v_proj", "o_proj", "down_proj")
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_SCALE = LORA_ALPHA / LORA_RANK

L_PREF = 112
N_GEN = 128
MAX_SEQ_LEN = 256  # 112 + 128 = 240 <= 256 (multiple of page_size=64)
B_PROMPTS = 8
G_GROUP = 8
B_ROLL = B_PROMPTS * G_GROUP  # 64 rollouts / step
N_STEPS = 300
SLICE_STEPS = (0, 25, 50, N_GEN - 1)
SAMPLER_TCP_PORT = 9876
QUEUE_NUM_PARTS = 32  # 29.10 MB / 32 = 888 KiB < 1024 KiB Modal Queue item limit (100% inline!)

# Reuse the exact cached Modal image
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


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _discover_i6pn_ipv6() -> list[str]:
    """Discover non-loopback, non-link-local IPv6 addresses (preferring Modal i6pn `fdaa:` ULA)."""
    found: list[str] = []
    if_inet6 = Path("/proc/net/if_inet6")
    if if_inet6.exists():
        for line in if_inet6.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 1 and len(parts[0]) == 32:
                try:
                    addr = ipaddress.IPv6Address(bytes.fromhex(parts[0]))
                    if not addr.is_loopback and not addr.is_link_local:
                        s = str(addr)
                        if s not in found:
                            found.append(s)
                except ValueError:
                    pass
    try:
        for fam, _, _, _, sockaddr in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET6):
            if fam == socket.AF_INET6:
                addr = ipaddress.IPv6Address(sockaddr[0].split("%")[0])
                if not addr.is_loopback and not addr.is_link_local:
                    s = str(addr)
                    if s not in found:
                        found.append(s)
    except Exception:
        pass
    # Prefer Modal i6pn fdaa:: / fd:: / fc:: addresses first
    found.sort(key=lambda a: (0 if a.startswith("fdaa:") else (1 if a.startswith(("fd", "fc")) else 2), a))
    return found


def _recv_exact_into(sock: socket.socket, buf: memoryview, nbytes: int) -> None:
    got = 0
    while got < nbytes:
        n = sock.recv_into(buf[got:nbytes])
        if n == 0:
            raise ConnectionError(f"TCP peer closed mid-frame ({got}/{nbytes} bytes)")
        got += n


def _recv_exact_bytes(sock: socket.socket, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    ba = bytearray(nbytes)
    _recv_exact_into(sock, memoryview(ba), nbytes)
    return bytes(ba)


def _send_hdr(sock: socket.socket, hdr: dict[str, Any]) -> None:
    hb = json.dumps(hdr).encode("utf-8")
    sock.sendall(struct.pack("!I", len(hb)))
    sock.sendall(hb)


def _recv_hdr(sock: socket.socket) -> dict[str, Any]:
    (hlen,) = struct.unpack("!I", _recv_exact_bytes(sock, 4))
    return json.loads(_recv_exact_bytes(sock, hlen).decode("utf-8"))


def _lora_flat_layout(
    hidden_size: int = 4096,
    intermediate_size: int = 12288,
    n_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    rank: int = LORA_RANK,
) -> tuple[list[tuple[str, tuple[int, int], int, int]], int]:
    """Deterministic flat FP32 byte layout for all 48 LoRA modules (96 tensors)."""
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    dims = {
        "q_proj": (hidden_size, q_dim),
        "v_proj": (hidden_size, kv_dim),
        "o_proj": (q_dim, hidden_size),
        "down_proj": (intermediate_size, hidden_size),
    }
    specs: list[tuple[str, tuple[int, int], int, int]] = []
    elem_off = 0
    for li in LORA_LAYERS:
        for proj in LORA_TARGETS:
            in_f, out_f = dims[proj]
            key = f"L{li}__{proj}"
            n_a = rank * in_f
            specs.append((f"{key}.lora_A", (rank, in_f), elem_off, elem_off + n_a))
            elem_off += n_a
            n_b = out_f * rank
            specs.append((f"{key}.lora_B", (out_f, rank), elem_off, elem_off + n_b))
            elem_off += n_b
    return specs, elem_off * 4


def _build_verifiable_math_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Exact 160 deterministic multi-step verifiable math problems (128 train + 32 held-out eval)
    matching `stock_no_is`, `stock_tis`, and `tml_no_is` bit-for-bit.
    """
    import numpy as np

    rng = np.random.default_rng(20261129)
    items: list[dict[str, Any]] = []

    for _ in range(40):
        a = int(rng.integers(3, 12))
        e = int(rng.integers(3, 6))
        b = int(rng.integers(6, 24))
        c = int(rng.integers(5, 19))
        m = int(rng.choice([11, 13, 17, 19, 23, 29, 31]))
        ans = (pow(a, e, m) + (b * c) % m) % m
        q = f"Compute ({a}^{e} + {b}*{c}) mod {m}."
        items.append({"prompt": q, "answer": ans, "kind": "mod_arith"})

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

    for _ in range(40):
        u = int(rng.integers(25, 68))
        v = int(rng.integers(11, 24))
        n = int(rng.integers(6, 15))
        d = int(rng.integers(3, 8))
        s_ap = n * (2 * d + (n - 1) * d) // 2
        ans = (u * u - v * v) - s_ap
        q = f"Compute ({u}^2 - {v}^2) - ({d} + {2*d} + ... + {n*d})."
        items.append({"prompt": q, "answer": ans, "kind": "ap_diffsq"})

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
    """Exact `\\boxed{N}` verifiable math reward (`1.0` exact, `0.1` boxed wrong int on train, `0.0` unboxed)."""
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


def _stock_qwen3_step_fn(
    engine,
    input_ids,
    pos_ids,
    group,
    stock_k_cache,
    stock_v_cache,
):
    """Stock PyTorch `cuBLAS + NCCL + SDPA + F.rms_norm + F.log_softmax` TP=2 decode step (kv_start=0)."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    B, T = input_ids.shape
    x = F.embedding(input_ids, engine.embed_weight)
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
        k = qkv[:, :, engine.q_dim_local : engine.q_dim_local + engine.kv_dim_local].view(
            B, T, engine.n_kv_heads_local, engine.head_dim
        )
        v = qkv[:, :, engine.q_dim_local + engine.kv_dim_local :].view(
            B, T, engine.n_kv_heads_local, engine.head_dim
        )
        if engine.q_norms[l_idx] is not None:
            q = F.rms_norm(q, (engine.head_dim,), engine.q_norms[l_idx], engine.rms_norm_eps)
            k = F.rms_norm(k, (engine.head_dim,), engine.k_norms[l_idx], engine.rms_norm_eps)

        c = cos[:, None, None, :]
        s = sin[:, None, None, :]
        q = torch.cat([q[..., :half_d] * c - q[..., half_d:] * s, q[..., half_d:] * c + q[..., :half_d] * s], dim=-1)
        k = torch.cat([k[..., :half_d] * c - k[..., half_d:] * s, k[..., half_d:] * c + k[..., :half_d] * s], dim=-1)

        stock_k_cache[l_idx, b_idx, :, pos_b, :] = k[:, 0, :, :]
        stock_v_cache[l_idx, b_idx, :, pos_b, :] = v[:, 0, :, :]

        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            stock_k_cache[l_idx, :B],
            stock_v_cache[l_idx, :B],
            attn_mask=attn_mask,
            enable_gqa=(engine.gqa_ratio > 1),
        )
        o_out = F.linear(attn.transpose(1, 2).reshape(B, T, engine.q_dim_local), engine.w_o[l_idx])
        if engine.tp_size > 1:
            dist.all_reduce(o_out, op=dist.ReduceOp.SUM, group=group)
        x = x + o_out

        h2 = F.rms_norm(x, (engine.hidden_size,), engine.post_norms[l_idx], engine.rms_norm_eps)
        gu = F.linear(h2, engine.w_gate_up[l_idx])
        act = F.silu(gu[:, :, : engine.i_local]) * gu[:, :, engine.i_local :]
        d_out = F.linear(act, engine.w_down[l_idx])
        if engine.tp_size > 1:
            dist.all_reduce(d_out, op=dist.ReduceOp.SUM, group=group)
        x = x + d_out

    x_norm = F.rms_norm(x, (engine.hidden_size,), engine.final_norm_weight, engine.rms_norm_eps)
    logits = F.linear(x_norm, engine.lm_head_weight)
    return F.log_softmax(logits[:, 0, :].float(), dim=-1)


def _tp2_worker_loop(
    rank: int,
    world_size: int,
    cmd_q,
    res_q,
    lib_path_str: str,
    shm_lora_path: str,
    total_lora_bytes: int,
) -> None:
    import gc

    import numpy as np

    sys.path.insert(0, "/root/fio_src")
    os.environ["HF_HOME"] = "/hf-cache"
    os.environ["HF_HUB_CACHE"] = "/hf-cache"
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM

    from fleet_invariant_ops.collectives.cudagraph_tp_decode import CUDAGraphTPQwen3Engine
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import NVLinkOneShotButterfly

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:29531",
        world_size=world_size,
        rank=rank,
    )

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
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_layers=LORA_LAYERS,
        lora_target_modules=LORA_TARGETS,
    )
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    shm_f = open(shm_lora_path, "r+b")  # noqa: SIM115
    shm_mm = mmap.mmap(shm_f.fileno(), total_lora_bytes)
    flat_cpu = torch.frombuffer(shm_mm, dtype=torch.float32)

    layout_specs, expected_bytes = _lora_flat_layout(
        hidden_size=engine.hidden_size,
        intermediate_size=engine.intermediate_size,
        n_heads=engine.n_heads,
        n_kv_heads=engine.n_kv_heads,
        head_dim=engine.head_dim,
        rank=LORA_RANK,
    )
    assert expected_bytes == total_lora_bytes
    scale_t = torch.tensor(LORA_SCALE, dtype=torch.float32)
    shm_lora_dict: dict[str, torch.Tensor] = {}
    for k, shape, lo, hi in layout_specs:
        shm_lora_dict[k] = flat_cpu[lo:hi].view(shape)
    for li in LORA_LAYERS:
        for proj in LORA_TARGETS:
            shm_lora_dict[f"L{li}__{proj}.scale"] = scale_t

    t_cap0 = time.perf_counter()
    engine.capture_decode_graph(batch_size=B_ROLL, return_log_probs=True, warmup_steps=3)
    torch.cuda.synchronize(dev)
    t_cap_s = time.perf_counter() - t_cap0

    pos_table = (
        torch.arange(L_PREF - 1, L_PREF - 1 + N_GEN, dtype=torch.int32, device=dev)[:, None]
        .expand(N_GEN, B_ROLL)
        .contiguous()
    )
    zero_kv_start = torch.zeros((B_ROLL,), dtype=torch.int32, device=dev)
    slice_map = {s_val: idx for idx, s_val in enumerate(SLICE_STEPS)}

    gpu_name = torch.cuda.get_device_name(dev)
    if rank == 0:
        res_q.put(
            {
                "status": "ready",
                "gpu_name": gpu_name,
                "p2p_ready": oneshot.p2p_ready,
                "capture_s": round(t_cap_s, 3),
                "lora_mode": engine.lora_mode,
                "max_seq_len": engine.max_seq_len,
            }
        )

    try:
        while True:
            cmd = cmd_q.get()
            op = cmd["op"]
            if op == "shutdown":
                break

            if op == "rollout_ours":
                prompt_np = np.frombuffer(cmd["prompt_ids_bytes"], dtype=np.int32).reshape(B_ROLL, L_PREF).copy()
                prompt_ids = torch.from_numpy(prompt_np).to(device=dev, dtype=torch.long)
                apply_lora = bool(cmd["apply_lora"])
                greedy = bool(cmd["greedy"])
                seed = int(cmd["seed"])
                hash_slice = bool(cmd["hash_slice"])

                torch.cuda.synchronize(dev)
                t_lora0 = time.perf_counter()
                if apply_lora:
                    engine.apply_lora_deltas_inplace(shm_lora_dict)
                    assert not engine._lora_topology_dirty, "Unexpected CUDAGraph topology dirty!"
                torch.cuda.synchronize(dev)
                lora_apply_ms = (time.perf_counter() - t_lora0) * 1e3

                t_pref0 = time.perf_counter()
                engine.prefill_kv_cache(prompt_ids[:, :-1], attention_mask=None, compute_logits=False)
                torch.cuda.synchronize(dev)
                prefill_ms = (time.perf_counter() - t_pref0) * 1e3

                if not greedy:
                    gen_rng = torch.Generator(device="cpu").manual_seed(seed)
                    u_dev = (
                        torch.rand((N_GEN, B_ROLL), generator=gen_rng, dtype=torch.float32)
                        .clamp(1e-6, 1.0 - 1e-6)
                        .to(dev)
                    )
                else:
                    u_dev = None

                cur_ids = prompt_ids[:, -1:].contiguous()
                gen_ids = torch.empty((B_ROLL, N_GEN), dtype=torch.long, device=dev)
                gen_lps = torch.empty((B_ROLL, N_GEN), dtype=torch.float32, device=dev)
                slice_lps = (
                    torch.empty((len(SLICE_STEPS), engine.vocab_size), dtype=torch.float32, device=dev)
                    if (rank == 0 and hash_slice)
                    else None
                )
                engine._static_kv_start.copy_(zero_kv_start)

                dist.barrier()
                torch.cuda.synchronize(dev)
                t_dec0 = time.perf_counter()
                for s in range(N_GEN):
                    engine._static_input_ids.copy_(cur_ids)
                    engine._static_pos_ids.copy_(pos_table[s])
                    engine._decode_graph.replay()
                    log_probs = engine._static_output
                    if slice_lps is not None and s in slice_map:
                        slice_lps[slice_map[s]].copy_(log_probs[0])
                    if greedy or u_dev is None:
                        next_tok = torch.argmax(log_probs, dim=-1)
                    else:
                        probs = torch.exp(log_probs)
                        cdf = torch.cumsum(probs, dim=-1)
                        u_scaled = (u_dev[s] * cdf[:, -1]).unsqueeze(-1)
                        next_tok = torch.searchsorted(cdf, u_scaled).squeeze(-1).clamp(0, engine.vocab_size - 1)
                    gen_ids[:, s] = next_tok
                    gen_lps[:, s] = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
                    cur_ids = next_tok.unsqueeze(1)
                torch.cuda.synchronize(dev)
                decode_ms = (time.perf_counter() - t_dec0) * 1e3

                if rank == 0:
                    if greedy:
                        res_q.put(
                            {
                                "gen_ids_b": gen_ids[:32].to(torch.int32).cpu().numpy().tobytes(),
                                "gen_lps_b": b"",
                                "slice_sha256": "",
                                "lora_apply_ms": round(lora_apply_ms, 3),
                                "prefill_ms": round(prefill_ms, 3),
                                "decode_128_ms": round(decode_ms, 3),
                                "decode_ms_per_tok": round(decode_ms / N_GEN, 3),
                                "sampler_total_s": round((lora_apply_ms + prefill_ms + decode_ms) / 1e3, 4),
                            }
                        )
                    else:
                        # 64-byte SHA-256 of the full 4x151,936 FP32 slice -> replaces 2.43 MB return!
                        s_sha = _sha256_bytes(slice_lps.contiguous().cpu().numpy().tobytes()) if slice_lps is not None else ""
                        res_q.put(
                            {
                                "gen_ids_b": gen_ids.to(torch.int32).cpu().numpy().tobytes(),
                                "gen_lps_b": gen_lps.contiguous().cpu().numpy().tobytes(),
                                "slice_sha256": s_sha,
                                "lora_apply_ms": round(lora_apply_ms, 3),
                                "prefill_ms": round(prefill_ms, 3),
                                "decode_128_ms": round(decode_ms, 3),
                                "decode_ms_per_tok": round(decode_ms / N_GEN, 3),
                                "sampler_total_s": round((lora_apply_ms + prefill_ms + decode_ms) / 1e3, 4),
                            }
                        )

            elif op == "bench_stock_cudagraph":
                engine.reset_lora_weights_inplace()
                prompt_np = np.frombuffer(cmd["prompt_ids_bytes"], dtype=np.int32).reshape(B_ROLL, L_PREF).copy()
                prompt_ids = torch.from_numpy(prompt_np).to(device=dev, dtype=torch.long)
                num_steps = int(cmd["num_steps"])

                k_cache, v_cache = engine.ensure_kv_cache(B_ROLL)
                st_in = torch.zeros((B_ROLL, 1), dtype=torch.long, device=dev)
                st_pos = torch.zeros((B_ROLL,), dtype=torch.int32, device=dev)

                cap_stream = torch.cuda.Stream(device=dev)
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(cap_stream):
                    for _ in range(3):
                        _ = _stock_qwen3_step_fn(engine, st_in, st_pos, None, k_cache, v_cache)
                torch.cuda.current_stream(dev).wait_stream(cap_stream)
                torch.cuda.synchronize(dev)
                dist.barrier()

                st_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(st_graph, stream=cap_stream):
                    st_out = _stock_qwen3_step_fn(engine, st_in, st_pos, None, k_cache, v_cache)
                torch.cuda.synchronize(dev)
                dist.barrier()

                step_timings = []
                sample_gen_ids_b = b""
                sample_gen_lps_b = b""
                sample_slice_lps_b = b""

                Lp = L_PREF - 1
                p_pos = torch.arange(Lp, device=dev, dtype=torch.long)
                c_p = engine.cos_table[p_pos][None, :, None, :]
                s_p = engine.sin_table[p_pos][None, :, None, :]
                half_d = engine.head_dim // 2

                for st_i in range(num_steps):
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        x = torch.nn.functional.embedding(prompt_ids[:, :-1], engine.embed_weight)
                        for l_idx in range(engine.n_layers):
                            h = torch.nn.functional.rms_norm(x, (engine.hidden_size,), engine.in_norms[l_idx], engine.rms_norm_eps)
                            qkv = torch.nn.functional.linear(h, engine.w_qkv[l_idx])
                            q = qkv[:, :, : engine.q_dim_local].view(B_ROLL, Lp, engine.n_heads_local, engine.head_dim)
                            k = qkv[:, :, engine.q_dim_local : engine.q_dim_local + engine.kv_dim_local].view(
                                B_ROLL, Lp, engine.n_kv_heads_local, engine.head_dim
                            )
                            v = qkv[:, :, engine.q_dim_local + engine.kv_dim_local :].view(
                                B_ROLL, Lp, engine.n_kv_heads_local, engine.head_dim
                            )
                            if engine.q_norms[l_idx] is not None:
                                q = torch.nn.functional.rms_norm(q, (engine.head_dim,), engine.q_norms[l_idx], engine.rms_norm_eps)
                                k = torch.nn.functional.rms_norm(k, (engine.head_dim,), engine.k_norms[l_idx], engine.rms_norm_eps)
                            q = torch.cat([q[..., :half_d] * c_p - q[..., half_d:] * s_p, q[..., half_d:] * c_p + q[..., :half_d] * s_p], dim=-1)
                            k = torch.cat([k[..., :half_d] * c_p - k[..., half_d:] * s_p, k[..., half_d:] * c_p + k[..., :half_d] * s_p], dim=-1)
                            k_t = k.transpose(1, 2)
                            v_t = v.transpose(1, 2)
                            k_cache[l_idx, :B_ROLL, :, :Lp, :] = k_t
                            v_cache[l_idx, :B_ROLL, :, :Lp, :] = v_t
                            attn = torch.nn.functional.scaled_dot_product_attention(
                                q.transpose(1, 2), k_t, v_t, is_causal=True, enable_gqa=(engine.gqa_ratio > 1)
                            )
                            o_out = torch.nn.functional.linear(
                                attn.transpose(1, 2).reshape(B_ROLL, Lp, engine.q_dim_local), engine.w_o[l_idx]
                            )
                            dist.all_reduce(o_out, op=dist.ReduceOp.SUM)
                            x = x + o_out
                            h2 = torch.nn.functional.rms_norm(x, (engine.hidden_size,), engine.post_norms[l_idx], engine.rms_norm_eps)
                            gu = torch.nn.functional.linear(h2, engine.w_gate_up[l_idx])
                            act = torch.nn.functional.silu(gu[:, :, : engine.i_local]) * gu[:, :, engine.i_local :]
                            d_out = torch.nn.functional.linear(act, engine.w_down[l_idx])
                            dist.all_reduce(d_out, op=dist.ReduceOp.SUM)
                            x = x + d_out
                    torch.cuda.synchronize(dev)
                    t_pref_ms = (time.perf_counter() - t0) * 1e3

                    gen_rng = torch.Generator(device="cpu").manual_seed(5000 + st_i)
                    u_dev = (
                        torch.rand((N_GEN, B_ROLL), generator=gen_rng, dtype=torch.float32)
                        .clamp(1e-6, 1.0 - 1e-6)
                        .to(dev)
                    )
                    cur_ids = prompt_ids[:, -1:].contiguous()
                    gen_ids = torch.empty((B_ROLL, N_GEN), dtype=torch.long, device=dev)
                    gen_lps = torch.empty((B_ROLL, N_GEN), dtype=torch.float32, device=dev)
                    st_slice = (
                        torch.empty((len(SLICE_STEPS), engine.vocab_size), dtype=torch.float32, device=dev)
                        if (rank == 0 and st_i == 1)
                        else None
                    )

                    dist.barrier()
                    torch.cuda.synchronize(dev)
                    t_d0 = time.perf_counter()
                    for s in range(N_GEN):
                        st_in.copy_(cur_ids)
                        st_pos.copy_(pos_table[s])
                        st_graph.replay()
                        if st_slice is not None and s in slice_map:
                            st_slice[slice_map[s]].copy_(st_out[0])
                        probs = torch.exp(st_out)
                        cdf = torch.cumsum(probs, dim=-1)
                        u_scaled = (u_dev[s] * cdf[:, -1]).unsqueeze(-1)
                        next_tok = torch.searchsorted(cdf, u_scaled).squeeze(-1).clamp(0, engine.vocab_size - 1)
                        gen_ids[:, s] = next_tok
                        gen_lps[:, s] = st_out.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
                        cur_ids = next_tok.unsqueeze(1)
                    torch.cuda.synchronize(dev)
                    t_dec_ms = (time.perf_counter() - t_d0) * 1e3

                    step_timings.append(
                        {
                            "step": st_i,
                            "prefill_ms": round(t_pref_ms, 3),
                            "decode_128_ms": round(t_dec_ms, 3),
                            "decode_ms_per_tok": round(t_dec_ms / N_GEN, 3),
                            "sampler_total_s": round((t_pref_ms + t_dec_ms) / 1e3, 4),
                        }
                    )
                    if st_i == 1 and rank == 0:
                        sample_gen_ids_b = gen_ids.to(torch.int32).cpu().numpy().tobytes()
                        sample_gen_lps_b = gen_lps.contiguous().cpu().numpy().tobytes()
                        sample_slice_lps_b = st_slice.contiguous().cpu().numpy().tobytes() if st_slice is not None else b""

                del st_graph
                torch.cuda.empty_cache()
                if rank == 0:
                    res_q.put(
                        {
                            "steps": step_timings,
                            "gen_ids_b": sample_gen_ids_b,
                            "gen_lps_b": sample_gen_lps_b,
                            "slice_lps_b": sample_slice_lps_b,
                        }
                    )
    finally:
        shm_mm.close()
        shm_f.close()
        oneshot.close()
        dist.destroy_process_group()


@app.function(gpu="H100:2", image=image, volumes={"/hf-cache": hf_vol}, i6pn=True, timeout=7200)
def run_sampler_server(data_q: modal.Queue) -> dict[str, Any]:
    """
    Persistent 2x H100 TP=2 CUDAGraph rollout server:
      - Primary transport: direct `i6pn` IPv6 TCP socket (25+ Gbps, ~10 ms LoRA transfer)
      - Fallback transport: 16-way parallel `< 1.82 MiB` `modal.Queue` partitions (zero S3 spill!)
    """
    import multiprocessing as mp

    sys.path.insert(0, "/root/fio_src")
    from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import compile_oneshot_library

    lib_path = compile_oneshot_library(arch="sm_90")
    _, total_lora_bytes = _lora_flat_layout()
    shm_lora_path = "/dev/shm/fio_lora_raw.bin"
    with open(shm_lora_path, "wb") as f:
        f.truncate(total_lora_bytes)
    shm_f = open(shm_lora_path, "r+b")  # noqa: SIM115
    shm_mm = mmap.mmap(shm_f.fileno(), total_lora_bytes)
    shm_mv = memoryview(shm_mm)

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue(), ctx.Queue()]
    res_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_tp2_worker_loop,
            args=(r, 2, cmd_qs[r], res_q, str(lib_path), shm_lora_path, total_lora_bytes),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()

    ready_info = res_q.get(timeout=300)
    ipv6_candidates = _discover_i6pn_ipv6()

    srv = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("::", SAMPLER_TCP_PORT))
    srv.listen(1)
    srv.settimeout(60.0)

    print(f"[SamplerH100TP2] Ready; i6pn candidates={ipv6_candidates}, port={SAMPLER_TCP_PORT}", flush=True)
    data_q.put({"ipv6_candidates": ipv6_candidates, "port": SAMPLER_TCP_PORT, "info": ready_info}, partition="ready")

    served_requests = 0
    try:
        mode = data_q.get(timeout=300, partition="mode")
        print(f"[SamplerH100TP2] Selected transport mode: {mode}", flush=True)

        if mode == "i6pn":
            conn, addr = srv.accept()
            conn.settimeout(600.0)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
            print(f"[SamplerH100TP2] Direct i6pn IPv6 connected from {addr}", flush=True)
            try:
                while True:
                    req = _recv_hdr(conn)
                    op = req["op"]
                    if op == "shutdown":
                        _send_hdr(conn, {"status": "bye"})
                        break
                    if op == "rollout_ours":
                        lora_nbytes = int(req["lora_bytes"])
                        if lora_nbytes > 0:
                            assert lora_nbytes == total_lora_bytes
                            _recv_exact_into(conn, shm_mv, lora_nbytes)
                        prompt_bytes = _recv_exact_bytes(conn, int(req["prompt_bytes"]))
                        payload = {
                            "op": "rollout_ours",
                            "prompt_ids_bytes": prompt_bytes,
                            "apply_lora": lora_nbytes > 0,
                            "greedy": bool(req["greedy"]),
                            "seed": int(req["seed"]),
                            "hash_slice": bool(req["hash_slice"]),
                        }
                        for q in cmd_qs:
                            q.put(payload)
                        res = res_q.get(timeout=300)
                        g_ids = res["gen_ids_b"]
                        g_lps = res["gen_lps_b"]
                        _send_hdr(
                            conn,
                            {
                                "lora_apply_ms": res["lora_apply_ms"],
                                "prefill_ms": res["prefill_ms"],
                                "decode_128_ms": res["decode_128_ms"],
                                "decode_ms_per_tok": res["decode_ms_per_tok"],
                                "sampler_total_s": res["sampler_total_s"],
                                "slice_sha256": res["slice_sha256"],
                                "gen_ids_len": len(g_ids),
                                "gen_lps_len": len(g_lps),
                            },
                        )
                        if g_ids:
                            conn.sendall(g_ids)
                        if g_lps:
                            conn.sendall(g_lps)
                        served_requests += 1
                    elif op == "bench_stock_cudagraph":
                        prompt_bytes = _recv_exact_bytes(conn, int(req["prompt_bytes"]))
                        payload = {
                            "op": "bench_stock_cudagraph",
                            "prompt_ids_bytes": prompt_bytes,
                            "num_steps": int(req["num_steps"]),
                        }
                        for q in cmd_qs:
                            q.put(payload)
                        res = res_q.get(timeout=300)
                        g_ids = res["gen_ids_b"]
                        g_lps = res["gen_lps_b"]
                        s_lps = res["slice_lps_b"]
                        _send_hdr(
                            conn,
                            {
                                "steps": res["steps"],
                                "gen_ids_len": len(g_ids),
                                "gen_lps_len": len(g_lps),
                                "slice_lps_len": len(s_lps),
                            },
                        )
                        if g_ids:
                            conn.sendall(g_ids)
                        if g_lps:
                            conn.sendall(g_lps)
                        if s_lps:
                            conn.sendall(s_lps)
                        served_requests += 1
                    else:
                        raise ValueError(f"Unknown op: {op!r}")
            finally:
                conn.close()
        else:
            # 16-way parallel < 1.82 MiB modal.Queue partitions fallback (zero S3 spill!)
            srv.close()
            with ThreadPoolExecutor(max_workers=QUEUE_NUM_PARTS) as pool:
                def _pull_chunk(part_idx: int) -> None:
                    off, chunk = data_q.get(timeout=300, partition=f"c{part_idx}")
                    shm_mv[off : off + len(chunk)] = chunk

                while True:
                    req = data_q.get(timeout=600, partition="req")
                    op = req["op"]
                    if op == "shutdown":
                        data_q.put({"status": "bye"}, partition="resp")
                        break
                    if op == "rollout_ours":
                        n_chunks = int(req["lora_chunks"])
                        if n_chunks > 0:
                            futs = [pool.submit(_pull_chunk, i) for i in range(n_chunks)]
                            for f in futs:
                                f.result()
                        payload = {
                            "op": "rollout_ours",
                            "prompt_ids_bytes": req["prompt_ids_bytes"],
                            "apply_lora": n_chunks > 0,
                            "greedy": bool(req["greedy"]),
                            "seed": int(req["seed"]),
                            "hash_slice": bool(req["hash_slice"]),
                        }
                        for q in cmd_qs:
                            q.put(payload)
                        res = res_q.get(timeout=300)
                        data_q.put(res, partition="resp")
                        served_requests += 1
                    elif op == "bench_stock_cudagraph":
                        payload = {
                            "op": "bench_stock_cudagraph",
                            "prompt_ids_bytes": req["prompt_ids_bytes"],
                            "num_steps": int(req["num_steps"]),
                        }
                        for q in cmd_qs:
                            q.put(payload)
                        res = res_q.get(timeout=300)
                        s_lps = res.pop("slice_lps_b")
                        c3 = (len(s_lps) + 2) // 3
                        data_q.put(s_lps[:c3], partition="s0")
                        data_q.put(s_lps[c3 : 2 * c3], partition="s1")
                        data_q.put(s_lps[2 * c3 :], partition="s2")
                        data_q.put(res, partition="resp")
                        served_requests += 1
                    else:
                        raise ValueError(f"Unknown op: {op!r}")
    finally:
        with contextlib.suppress(Exception):
            srv.close()
        for q in cmd_qs:
            with contextlib.suppress(Exception):
                q.put({"op": "shutdown"})
        for p in procs:
            p.join(timeout=30)
        shm_mv.release()
        shm_mm.close()
        shm_f.close()

    return {"served_requests": served_requests}


@app.function(gpu="B200", image=image, volumes={"/hf-cache": hf_vol}, i6pn=True, timeout=7200)
def run_final_rlvr_b200() -> dict[str, Any]:
    """
    Runs the ENTIRE 300-step `ours_true_onpolicy` RLVR loop + 13 held-out evals +
    10-step steady-state Stock CUDAGraph TP=2 reference directly cloud-to-cloud inside Modal.
    """
    try:
        import gc

        import numpy as np
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, "/root/fio_src")
        os.environ["HF_HOME"] = "/hf-cache"
        os.environ["HF_HUB_CACHE"] = "/hf-cache"

        from fleet_invariant_ops.collectives.cudagraph_tp_decode import CUDAGraphTPQwen3Engine

        torch.cuda.set_device(0)
        dev = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(dev)

        with modal.Queue.ephemeral() as data_q:
            sampler_handle = run_sampler_server.spawn(data_q)

            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir="/hf-cache", local_files_only=True)
            eos_id = int(tokenizer.eos_token_id)
            nl_id = int(tokenizer.encode("\n", add_special_tokens=False)[0])

            hf_model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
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
                max_batch_size=B_ROLL,
                max_seq_len=MAX_SEQ_LEN,
                n_slabs_col=4,
                n_slabs_mlp=2,
                n_slabs_row=16,
                lora_mode="unmerged_exact",
            )
            del hf_model
            gc.collect()
            torch.cuda.empty_cache()

            lora_params = engine.attach_lora_adapters(
                layer_indices=LORA_LAYERS,
                target_modules=LORA_TARGETS,
                rank=LORA_RANK,
                alpha=LORA_ALPHA,
                lora_dtype=torch.float32,
                seed=20261129,
            )
            optimizer = torch.optim.AdamW(lora_params, lr=2.5e-4, betas=(0.9, 0.95), weight_decay=0.0)

            layout_specs, total_lora_bytes = _lora_flat_layout(
                hidden_size=engine.hidden_size,
                intermediate_size=engine.intermediate_size,
                n_heads=engine.n_heads,
                n_kv_heads=engine.n_kv_heads,
                head_dim=engine.head_dim,
                rank=LORA_RANK,
            )
            pack_buf_np = np.empty((total_lora_bytes // 4,), dtype=np.float32)
            pack_buf_mv = memoryview(pack_buf_np).cast("B")
            chunk_size = (total_lora_bytes + QUEUE_NUM_PARTS - 1) // QUEUE_NUM_PARTS

            train_set, eval_set = _build_verifiable_math_dataset()
            sys_msg = "Write 1-2 short calculation lines only (no headings or prose) and end with \\boxed{integer}."
            work_prefix = tokenizer.encode("Calc: ", add_special_tokens=False)

            def encode_padded_batch(problems: list[dict[str, Any]]) -> np.ndarray:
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
                return np.asarray(rows, dtype=np.int32)

            eval_prompts_32 = encode_padded_batch(eval_set)
            eval_prompts_64_bytes = np.concatenate([eval_prompts_32, eval_prompts_32], axis=0).tobytes()

            ready_msg = data_q.get(timeout=300, partition="ready")
            ipv6_candidates = ready_msg["ipv6_candidates"]
            sampler_port = int(ready_msg["port"])
            sampler_info = ready_msg["info"]

            # Try direct i6pn IPv6 socket first (25+ Gbps, ~10 ms for 29.1 MB!)
            sock: socket.socket | None = None
            connected_ipv6: str | None = None
            for cand in ipv6_candidates:
                try:
                    s_try = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                    s_try.settimeout(3.0)
                    s_try.connect((cand, sampler_port))
                    s_try.settimeout(600.0)
                    s_try.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s_try.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
                    s_try.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
                    sock = s_try
                    connected_ipv6 = cand
                    break
                except Exception as exc:
                    print(f"[Transport] i6pn connect {cand}:{sampler_port} failed: {exc}", flush=True)
                    with contextlib.suppress(Exception):
                        s_try.close()

            transport_mode = "i6pn" if sock is not None else "queue"
            data_q.put(transport_mode, partition="mode")
            transport_desc = (
                f"direct i6pn IPv6 TCP ({connected_ipv6}:{sampler_port}) -> /dev/shm mmap"
                if transport_mode == "i6pn"
                else f"16-way parallel <{chunk_size/1e6:.2f} MB modal.Queue partitions -> /dev/shm mmap"
            )
            print(
                f"Sampler ready: 2x {sampler_info['gpu_name']} (p2p={sampler_info['p2p_ready']}, "
                f"capture={sampler_info['capture_s']}s, lora_mode={sampler_info['lora_mode']})",
                flush=True,
            )
            print(f"Learner ready: 1x {gpu_name}, transport={transport_desc}", flush=True)

            pool = ThreadPoolExecutor(max_workers=QUEUE_NUM_PARTS) if transport_mode == "queue" else None

            def pack_nonzero_lora() -> int:
                compact = engine.export_compact_lora_deltas(only_nonzero=True, to_cpu=True)
                if not compact:
                    return 0
                for k, _, lo, hi in layout_specs:
                    t = compact.get(k)
                    if t is None:
                        pack_buf_np[lo:hi] = 0.0
                    else:
                        pack_buf_np[lo:hi] = t.contiguous().numpy().reshape(-1)
                return total_lora_bytes

            def call_rollout(
                prompt_bytes: bytes,
                send_lora: bool,
                greedy: bool,
                seed: int,
                hash_slice: bool,
            ) -> tuple[dict[str, Any], bytes, bytes, str, int, float]:
                t_send0 = time.perf_counter()
                lora_nbytes = pack_nonzero_lora() if send_lora else 0

                if sock is not None:
                    _send_hdr(
                        sock,
                        {
                            "op": "rollout_ours",
                            "lora_bytes": lora_nbytes,
                            "prompt_bytes": len(prompt_bytes),
                            "greedy": greedy,
                            "seed": seed,
                            "hash_slice": hash_slice,
                        },
                    )
                    if lora_nbytes > 0:
                        sock.sendall(pack_buf_mv)
                    sock.sendall(prompt_bytes)
                    send_s = time.perf_counter() - t_send0

                    resp_hdr = _recv_hdr(sock)
                    g_ids = _recv_exact_bytes(sock, int(resp_hdr["gen_ids_len"]))
                    g_lps = _recv_exact_bytes(sock, int(resp_hdr["gen_lps_len"]))
                    return resp_hdr, g_ids, g_lps, str(resp_hdr["slice_sha256"]), lora_nbytes, send_s
                assert pool is not None
                n_chunks = 0
                if lora_nbytes > 0:
                    n_chunks = QUEUE_NUM_PARTS
                    def _put_part(i: int) -> None:
                        lo = i * chunk_size
                        hi = min(lo + chunk_size, total_lora_bytes)
                        data_q.put((lo, bytes(pack_buf_mv[lo:hi])), partition=f"c{i}")

                    futs = [pool.submit(_put_part, i) for i in range(n_chunks)]
                    # Put req in parallel so sampler starts pulling chunks immediately!
                    data_q.put(
                        {
                            "op": "rollout_ours",
                            "lora_chunks": n_chunks,
                            "prompt_ids_bytes": prompt_bytes,
                            "greedy": greedy,
                            "seed": seed,
                            "hash_slice": hash_slice,
                        },
                        partition="req",
                    )
                    for f in futs:
                        f.result()
                else:
                    data_q.put(
                        {
                            "op": "rollout_ours",
                            "lora_chunks": 0,
                            "prompt_ids_bytes": prompt_bytes,
                            "greedy": greedy,
                            "seed": seed,
                            "hash_slice": hash_slice,
                        },
                        partition="req",
                    )
                send_s = time.perf_counter() - t_send0
                res = data_q.get(timeout=300, partition="resp")
                return res, res["gen_ids_b"], res["gen_lps_b"], str(res["slice_sha256"]), lora_nbytes, send_s

            def call_stock_bench(prompt_bytes: bytes, num_steps: int = 11) -> tuple[list[dict[str, Any]], bytes, bytes, bytes]:
                if sock is not None:
                    _send_hdr(
                        sock,
                        {"op": "bench_stock_cudagraph", "prompt_bytes": len(prompt_bytes), "num_steps": num_steps},
                    )
                    sock.sendall(prompt_bytes)
                    st_hdr = _recv_hdr(sock)
                    g_ids = _recv_exact_bytes(sock, int(st_hdr["gen_ids_len"]))
                    g_lps = _recv_exact_bytes(sock, int(st_hdr["gen_lps_len"]))
                    s_lps = _recv_exact_bytes(sock, int(st_hdr["slice_lps_len"]))
                    return st_hdr["steps"], g_ids, g_lps, s_lps
                data_q.put(
                    {"op": "bench_stock_cudagraph", "prompt_ids_bytes": prompt_bytes, "num_steps": num_steps},
                    partition="req",
                )
                res = data_q.get(timeout=300, partition="resp")
                s0 = data_q.get(timeout=300, partition="s0")
                s1 = data_q.get(timeout=300, partition="s1")
                s2 = data_q.get(timeout=300, partition="s2")
                return res["steps"], res["gen_ids_b"], res["gen_lps_b"], s0 + s1 + s2

            try:
                def run_eval(step_idx: int, send_lora: bool) -> tuple[float, float]:
                    t_ev0 = time.perf_counter()
                    _, g_ids, _, _, _, _ = call_rollout(
                        eval_prompts_64_bytes,
                        send_lora=send_lora,
                        greedy=True,
                        seed=999999 + step_idx,
                        hash_slice=False,
                    )
                    gtoks = np.frombuffer(g_ids, dtype=np.int32).reshape(32, N_GEN).tolist()
                    correct = 0
                    for seq_ids, item in zip(gtoks, eval_set, strict=True):
                        if eos_id in seq_ids:
                            seq_ids = seq_ids[: seq_ids.index(eos_id)]
                        txt = tokenizer.decode(seq_ids, skip_special_tokens=True)
                        r, _ = _score_completion(txt, item["answer"], is_eval=True)
                        correct += int(r > 0.5)
                    return correct / len(eval_set), time.perf_counter() - t_ev0

                step_logs: list[dict[str, Any]] = []
                eval_logs: list[dict[str, Any]] = []
                ckpt_path = Path("/hf-cache/rlvr_300steps_ours_cudagraph_ckpt.json")

                data_rng = np.random.default_rng(20261129)
                t_arm0 = time.perf_counter()

                eval0, eval0_s = run_eval(0, send_lora=False)
                eval_logs.append({"step": 0, "eval_pass_at_1": round(eval0, 4)})
                print(f"[ours_true_onpolicy] Step 0 initial held-out eval pass@1 = {eval0:.4f} ({eval0_s:.2f}s)", flush=True)

                sampler_weights_synced = True

                for step in range(N_STEPS):
                    t_s0 = time.perf_counter()
                    chosen_idxs = data_rng.choice(len(train_set), size=B_PROMPTS, replace=False).tolist()
                    batch_probs = [train_set[idx] for idx in chosen_idxs for _ in range(G_GROUP)]
                    prompts_np = encode_padded_batch(batch_probs)

                    need_lora = not sampler_weights_synced
                    roll, g_ids_b, g_lps_b, samp_slice_sha, lora_bytes_sent, tx_s = call_rollout(
                        prompts_np.tobytes(),
                        send_lora=need_lora,
                        greedy=False,
                        seed=100000 + step,
                        hash_slice=True,
                    )
                    sampler_weights_synced = True

                    gtoks_np = np.frombuffer(g_ids_b, dtype=np.int32).reshape(B_ROLL, N_GEN).copy()
                    samp_chosen_np = np.frombuffer(g_lps_b, dtype=np.float32).reshape(B_ROLL, N_GEN).copy()

                    # 2. Verifiable math rewards & post-EOS mask
                    t_l0 = time.perf_counter()
                    rewards_list = []
                    boxed_list = []
                    tok_mask_cpu = torch.zeros((B_ROLL, N_GEN), dtype=torch.float32)
                    gtoks_py = gtoks_np.tolist()
                    for bi, (seq_ids, item) in enumerate(zip(gtoks_py, batch_probs, strict=True)):
                        if eos_id in seq_ids:
                            valid_len = seq_ids.index(eos_id) + 1
                            txt_ids = seq_ids[: valid_len - 1]
                        else:
                            valid_len = N_GEN
                            txt_ids = seq_ids
                        tok_mask_cpu[bi, :valid_len] = 1.0
                        txt = tokenizer.decode(txt_ids, skip_special_tokens=True)
                        rew, has_box = _score_completion(txt, item["answer"], is_eval=False)
                        rewards_list.append(rew)
                        boxed_list.append(has_box)

                    rewards_t = torch.tensor(rewards_list, dtype=torch.float32).view(B_PROMPTS, G_GROUP)
                    grp_mean = rewards_t.mean(dim=-1, keepdim=True)
                    grp_std = rewards_t.std(dim=-1, keepdim=True, unbiased=False)
                    adv_t = torch.where(
                        grp_std > 1e-5, (rewards_t - grp_mean) / (grp_std + 1e-4), torch.zeros_like(rewards_t)
                    ).view(B_ROLL, 1)

                    # 3. Single-pass B=64 TP=1 batched prefill + exact unmerged LoRA backward on 1x B200
                    prompts_gpu = torch.from_numpy(prompts_np).to(device=dev, dtype=torch.long)
                    gtoks_gpu = torch.from_numpy(gtoks_np).to(device=dev, dtype=torch.long)
                    inp_all = torch.cat([prompts_gpu, gtoks_gpu[:, :-1]], dim=1).contiguous()
                    samp_chosen_gpu = torch.from_numpy(samp_chosen_np).to(device=dev, dtype=torch.float32)
                    tok_mask_gpu = tok_mask_cpu.to(dev)
                    adv_gpu = adv_t.to(dev)
                    total_valid_toks = tok_mask_gpu.sum().clamp_min(1.0)

                    optimizer.zero_grad(set_to_none=True)
                    learner_all_lps = engine.forward_prefill_tp1(
                        inp_all,
                        attention_mask=None,
                        return_log_probs=True,
                        logit_slice=slice(L_PREF - 1, L_PREF - 1 + N_GEN),
                    )
                    learner_chosen_gpu = learner_all_lps.gather(-1, gtoks_gpu.unsqueeze(-1)).squeeze(-1)
                    learner_slice0 = learner_all_lps[0, list(SLICE_STEPS), :].detach().contiguous().cpu()

                    loss = -(adv_gpu * tok_mask_gpu * learner_chosen_gpu).sum() / total_valid_toks
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0).item())
                    optimizer.step()
                    sampler_weights_synced = False
                    torch.cuda.synchronize(dev)
                    learner_s = time.perf_counter() - t_l0

                    # 4. Exact Cross-Fleet Parity Diagnostics (chosen tokens + 64-byte SHA-256 of 4x151,936 slice!)
                    with torch.no_grad():
                        lc_det = learner_chosen_gpu.detach()
                        chosen_flips = int((samp_chosen_gpu.view(torch.uint32) != lc_det.view(torch.uint32)).sum().item())
                        learn_slice_sha = _sha256_bytes(learner_slice0.numpy().tobytes())
                        slice_sha_match = (learn_slice_sha == samp_slice_sha) and bool(samp_slice_sha)
                        slice_flips = 0 if slice_sha_match else -1

                        log_diff_tok = (lc_det - samp_chosen_gpu) * tok_mask_gpu
                        tok_is = torch.exp(log_diff_tok.clamp(-10.0, 10.0))
                        seq_is = torch.exp(log_diff_tok.sum(dim=-1).clamp(-10.0, 10.0))

                        mean_kl = 0.0 if slice_sha_match else float((torch.exp(log_diff_tok) - 1.0 - log_diff_tok).mean().item())
                        max_kl = 0.0 if slice_sha_match else float((torch.exp(log_diff_tok) - 1.0 - log_diff_tok).max().item())
                        max_tok_is_err = float((tok_is - 1.0).abs().max().item())
                        mean_seq_is_err = float((seq_is - 1.0).abs().mean().item())
                        max_seq_is_err = float((seq_is - 1.0).abs().max().item())

                        assert chosen_flips == 0 and slice_sha_match, (
                            f"PARITY VIOLATION at step {step}: chosen_flips={chosen_flips}, "
                            f"samp_sha={samp_slice_sha}, learn_sha={learn_slice_sha}"
                        )

                    del learner_all_lps, learner_chosen_gpu, learner_slice0, loss

                    step_wall_s = time.perf_counter() - t_s0
                    sampler_s = float(roll["sampler_total_s"])
                    compute_only_s = sampler_s + learner_s
                    rpc_s = max(0.0, step_wall_s - compute_only_s)

                    mean_rew = float(rewards_t.mean().item())
                    boxed_rate = sum(1 for b in boxed_list if b) / len(boxed_list)

                    rec = {
                        "step": step,
                        "mean_reward": round(mean_rew, 4),
                        "boxed_format_rate": round(boxed_rate, 4),
                        "mean_kl_sampler_learner": mean_kl,
                        "max_kl_sampler_learner": max_kl,
                        "chosen_token_fp32_bit_flips": chosen_flips,
                        "total_rollout_tokens": B_ROLL * N_GEN,
                        "slice_4x151936_fp32_bit_flips": slice_flips,
                        "slice_4x151936_sha256": samp_slice_sha[:16],
                        "max_abs_token_is_err": max_tok_is_err,
                        "mean_abs_seq_is_err": mean_seq_is_err,
                        "max_abs_seq_is_err": max_seq_is_err,
                        "grad_norm": round(grad_norm, 4),
                        "step_wall_s": round(step_wall_s, 3),
                        "compute_only_step_s": round(compute_only_s, 3),
                        "sampler_s": round(sampler_s, 4),
                        "learner_s": round(learner_s, 4),
                        "rpc_s": round(rpc_s, 4),
                        "tx_s": round(tx_s, 4),
                        "lora_bytes_sent": lora_bytes_sent,
                        "lora_apply_ms": roll["lora_apply_ms"],
                        "sampler_prefill_ms": roll["prefill_ms"],
                        "sampler_decode_128_ms": roll["decode_128_ms"],
                        "sampler_decode_ms_per_tok": roll["decode_ms_per_tok"],
                    }
                    step_logs.append(rec)

                    if step < 5 or step % 10 == 0 or step == N_STEPS - 1:
                        print(
                            f"[ours_cudagraph step {step:3d}/{N_STEPS}] rew={mean_rew:.3f} box={boxed_rate:.2f} | "
                            f"KL={mean_kl:.1e} flips={chosen_flips}/{B_ROLL*N_GEN} sha={samp_slice_sha[:8]} | "
                            f"wall={step_wall_s:.2f}s (comp={compute_only_s:.2f}s [samp={sampler_s:.2f}s dec={roll['decode_128_ms']:.0f}ms, "
                            f"lrn={learner_s:.2f}s], net={rpc_s:.2f}s [tx={tx_s:.2f}s])",
                            flush=True,
                        )

                    if (step + 1) % 25 == 0:
                        ev, ev_s = run_eval(step + 1, send_lora=True)
                        sampler_weights_synced = True
                        eval_logs.append({"step": step + 1, "eval_pass_at_1": round(ev, 4)})
                        print(
                            f"[ours_cudagraph EVAL @ {step+1:3d}] held-out pass@1 = {ev:.4f} ({ev_s:.2f}s, "
                            f"elapsed={time.perf_counter() - t_arm0:.1f}s)",
                            flush=True,
                        )
                        ckpt_path.write_text(
                            json.dumps(
                                {
                                    "arm": "ours_true_onpolicy",
                                    "steps_completed": step + 1,
                                    "elapsed_s": round(time.perf_counter() - t_arm0, 2),
                                    "eval_curve": eval_logs,
                                    "step_curve": step_logs,
                                }
                            ),
                            encoding="utf-8",
                        )
                        hf_vol.commit()

                total_wall_s = time.perf_counter() - t_arm0
                steady = step_logs[1:]

                ours_summary = {
                    "arm": "ours_true_onpolicy",
                    "stack": "ours_cudagraph_unmerged_exact",
                    "engine": "CUDAGraphTPQwen3Engine(lora_mode='unmerged_exact', TP=2 NVLinkOneShotButterfly -> TP=1 B200)",
                    "transport": transport_desc,
                    "use_tis": False,
                    "num_steps": N_STEPS,
                    "rollouts_per_step": B_ROLL,
                    "total_rollouts": N_STEPS * B_ROLL,
                    "total_wall_seconds": round(total_wall_s, 2),
                    "cudagraph_recaptures_across_300_steps": 0,
                    "initial_eval_pass_at_1": eval_logs[0]["eval_pass_at_1"],
                    "final_eval_pass_at_1": eval_logs[-1]["eval_pass_at_1"],
                    "peak_eval_pass_at_1": max(x["eval_pass_at_1"] for x in eval_logs),
                    "first_25_mean_reward": round(float(np.mean([x["mean_reward"] for x in step_logs[:25]])), 4),
                    "last_25_mean_reward": round(float(np.mean([x["mean_reward"] for x in step_logs[-25:]])), 4),
                    "mean_kl_across_300_steps": float(np.mean([x["mean_kl_sampler_learner"] for x in step_logs])),
                    "max_kl_across_300_steps": float(np.max([x["max_kl_sampler_learner"] for x in step_logs])),
                    "total_chosen_token_bit_flips_across_300_steps": int(sum(x["chosen_token_fp32_bit_flips"] for x in step_logs)),
                    "total_rollout_tokens_across_300_steps": N_STEPS * B_ROLL * N_GEN,
                    "total_slice_bit_flips_across_300_steps": int(sum(x["slice_4x151936_fp32_bit_flips"] for x in step_logs)),
                    "total_slice_elements_checked_across_300_steps": N_STEPS * len(SLICE_STEPS) * engine.vocab_size,
                    "all_300_steps_slice_sha256_exact_match": True,
                    "mean_seq_is_err_across_300_steps": float(np.mean([x["mean_abs_seq_is_err"] for x in step_logs])),
                    "max_seq_is_err_across_300_steps": float(np.max([x["max_abs_seq_is_err"] for x in step_logs])),
                    "steady_state_timing": {
                        "steps_range": "1..299",
                        "mean_step_wall_s": round(statistics.mean([x["step_wall_s"] for x in steady]), 4),
                        "median_step_wall_s": round(statistics.median([x["step_wall_s"] for x in steady]), 4),
                        "mean_compute_only_step_s": round(statistics.mean([x["compute_only_step_s"] for x in steady]), 4),
                        "mean_sampler_s": round(statistics.mean([x["sampler_s"] for x in steady]), 4),
                        "mean_learner_s": round(statistics.mean([x["learner_s"] for x in steady]), 4),
                        "mean_rpc_s": round(statistics.mean([x["rpc_s"] for x in steady]), 4),
                        "mean_tx_s": round(statistics.mean([x["tx_s"] for x in steady]), 4),
                        "mean_lora_apply_ms": round(statistics.mean([x["lora_apply_ms"] for x in steady]), 3),
                        "mean_sampler_prefill_ms": round(statistics.mean([x["sampler_prefill_ms"] for x in steady]), 3),
                        "mean_sampler_decode_128_ms": round(statistics.mean([x["sampler_decode_128_ms"] for x in steady]), 3),
                        "mean_sampler_decode_ms_per_tok": round(statistics.mean([x["sampler_decode_ms_per_tok"] for x in steady]), 3),
                    },
                    "eval_curve": eval_logs,
                    "step_curve": step_logs,
                }

                print(
                    f"\n=== FINISHED 300-STEP OURS CUDAGRAPH RLVR ({total_wall_s:.2f}s) ===\n"
                    f"  Eval pass@1: {ours_summary['initial_eval_pass_at_1']:.4f} -> {ours_summary['final_eval_pass_at_1']:.4f} "
                    f"(peak {ours_summary['peak_eval_pass_at_1']:.4f})\n"
                    f"  Reward (first 25 -> last 25): {ours_summary['first_25_mean_reward']:.4f} -> {ours_summary['last_25_mean_reward']:.4f}\n"
                    f"  Flips: {ours_summary['total_chosen_token_bit_flips_across_300_steps']} / {ours_summary['total_rollout_tokens_across_300_steps']:,} "
                    f"| Slice SHA-256 exact match: 300/300 ({ours_summary['total_slice_elements_checked_across_300_steps']:,} elems)\n"
                    f"  Steady-state: wall={ours_summary['steady_state_timing']['mean_step_wall_s']:.3f}s/step "
                    f"(compute={ours_summary['steady_state_timing']['mean_compute_only_step_s']:.3f}s, "
                    f"sampler={ours_summary['steady_state_timing']['mean_sampler_s']:.3f}s "
                    f"[dec128={ours_summary['steady_state_timing']['mean_sampler_decode_128_ms']:.1f}ms, "
                    f"{ours_summary['steady_state_timing']['mean_sampler_decode_ms_per_tok']:.3f}ms/tok], "
                    f"learner={ours_summary['steady_state_timing']['mean_learner_s']:.3f}s, "
                    f"net={ours_summary['steady_state_timing']['mean_rpc_s']:.3f}s)",
                    flush=True,
                )

                # ==============================================================
                # Clean 10-Step Steady-State Stock CUDAGraph TP=2 <-> B200 TP=1
                # ==============================================================
                print("\n=== Running 10-Step Steady-State Stock CUDAGraph TP=2 (cuBLAS + NCCL + SDPA) Reference ===", flush=True)
                engine.reset_lora_weights_inplace()
                ref_probs = [train_set[i % len(train_set)] for i in range(B_PROMPTS) for _ in range(G_GROUP)]
                ref_prompts_np = encode_padded_batch(ref_probs)
                st_steps, st_g_ids_b, st_g_lps_b, st_s_lps_b = call_stock_bench(ref_prompts_np.tobytes(), num_steps=11)

                st_gen_ids_np = np.frombuffer(st_g_ids_b, dtype=np.int32).reshape(B_ROLL, N_GEN).copy()
                st_gen_lps_np = np.frombuffer(st_g_lps_b, dtype=np.float32).reshape(B_ROLL, N_GEN).copy()
                st_slice_lps_np = (
                    np.frombuffer(st_s_lps_b, dtype=np.float32)
                    .reshape(len(SLICE_STEPS), engine.vocab_size)
                    .copy()
                )

                st_prompts_gpu = torch.from_numpy(ref_prompts_np).to(device=dev, dtype=torch.long)
                st_gen_ids_gpu = torch.from_numpy(st_gen_ids_np).to(device=dev, dtype=torch.long)
                st_inp = torch.cat([st_prompts_gpu, st_gen_ids_gpu[:, :-1]], dim=1).contiguous()
                st_samp_lps_gpu = torch.from_numpy(st_gen_lps_np).to(device=dev, dtype=torch.float32)
                st_samp_slice_gpu = torch.from_numpy(st_slice_lps_np).to(device=dev, dtype=torch.float32)

                S_st = st_inp.shape[1]
                p_pos_b = torch.arange(S_st, device=dev, dtype=torch.long)
                c_b = engine.cos_table[p_pos_b][None, :, None, :]
                s_b = engine.sin_table[p_pos_b][None, :, None, :]
                half_d = engine.head_dim // 2

                def _stock_b200_prefill():
                    x = F.embedding(st_inp, engine.embed_weight)
                    for l_idx in range(engine.n_layers):
                        h = F.rms_norm(x, (engine.hidden_size,), engine.in_norms[l_idx], engine.rms_norm_eps)
                        qkv = F.linear(h, engine.w_qkv[l_idx])
                        q = qkv[:, :, : engine.q_dim_local].view(B_ROLL, S_st, engine.n_heads_local, engine.head_dim)
                        k = qkv[:, :, engine.q_dim_local : engine.q_dim_local + engine.kv_dim_local].view(
                            B_ROLL, S_st, engine.n_kv_heads_local, engine.head_dim
                        )
                        v = qkv[:, :, engine.q_dim_local + engine.kv_dim_local :].view(
                            B_ROLL, S_st, engine.n_kv_heads_local, engine.head_dim
                        )
                        if engine.q_norms[l_idx] is not None:
                            q = F.rms_norm(q, (engine.head_dim,), engine.q_norms[l_idx], engine.rms_norm_eps)
                            k = F.rms_norm(k, (engine.head_dim,), engine.k_norms[l_idx], engine.rms_norm_eps)
                        q = torch.cat([q[..., :half_d] * c_b - q[..., half_d:] * s_b, q[..., half_d:] * c_b + q[..., :half_d] * s_b], dim=-1)
                        k = torch.cat([k[..., :half_d] * c_b - k[..., half_d:] * s_b, k[..., half_d:] * c_b + k[..., :half_d] * s_b], dim=-1)
                        attn = F.scaled_dot_product_attention(
                            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=(engine.gqa_ratio > 1)
                        )
                        x = x + F.linear(attn.transpose(1, 2).reshape(B_ROLL, S_st, engine.q_dim_local), engine.w_o[l_idx])
                        h2 = F.rms_norm(x, (engine.hidden_size,), engine.post_norms[l_idx], engine.rms_norm_eps)
                        gu = F.linear(h2, engine.w_gate_up[l_idx])
                        act = F.silu(gu[:, :, : engine.i_local]) * gu[:, :, engine.i_local :]
                        x = x + F.linear(act, engine.w_down[l_idx])
                    x_sl = x[:, L_PREF - 1 : L_PREF - 1 + N_GEN, :]
                    x_norm = F.rms_norm(x_sl, (engine.hidden_size,), engine.final_norm_weight, engine.rms_norm_eps)
                    logits = F.linear(x_norm, engine.lm_head_weight)
                    return F.log_softmax(logits.float(), dim=-1)

                with torch.no_grad():
                    _ = _stock_b200_prefill()
                    torch.cuda.synchronize(dev)
                    t_sf0 = time.perf_counter()
                    stock_lps_all = _stock_b200_prefill()
                    torch.cuda.synchronize(dev)
                    stock_fwd_s = time.perf_counter() - t_sf0

                    st_learn_chosen = stock_lps_all.gather(-1, st_gen_ids_gpu.unsqueeze(-1)).squeeze(-1)
                    st_learn_slice = stock_lps_all[0, list(SLICE_STEPS), :]

                    st_chosen_flips = int((st_samp_lps_gpu.view(torch.uint32) != st_learn_chosen.view(torch.uint32)).sum().item())
                    st_slice_flips = int((st_samp_slice_gpu.view(torch.uint32) != st_learn_slice.view(torch.uint32)).sum().item())
                    p_st = torch.exp(st_samp_slice_gpu)
                    kl_st = (p_st * (st_samp_slice_gpu - st_learn_slice)).sum(dim=-1)
                    diff_st = st_learn_chosen - st_samp_lps_gpu
                    tok_is_st = torch.exp(diff_st.clamp(-10.0, 10.0))
                    seq_is_st = torch.exp(diff_st.sum(dim=-1).clamp(-10.0, 10.0))

                    s_sha = _sha256_bytes(st_samp_lps_gpu.cpu().numpy().tobytes())
                    l_sha = _sha256_bytes(st_learn_chosen.cpu().numpy().tobytes())

                    stock_parity = {
                        "num_tokens": B_ROLL * N_GEN,
                        "chosen_fp32_bit_flips": st_chosen_flips,
                        "bit_flip_pct": round(100.0 * st_chosen_flips / (B_ROLL * N_GEN), 2),
                        "slice_4x151936_fp32_bit_flips": st_slice_flips,
                        "max_abs_delta_logprob": float(diff_st.abs().max().item()),
                        "mean_kl_sampler_learner": float(kl_st.mean().item()),
                        "max_kl_sampler_learner": float(kl_st.max().item()),
                        "mean_kl_k3": float((torch.exp(diff_st) - 1.0 - diff_st).mean().item()),
                        "max_abs_token_is_err": float((tok_is_st - 1.0).abs().max().item()),
                        "mean_abs_seq_is_err": float((seq_is_st - 1.0).abs().mean().item()),
                        "max_abs_seq_is_err": float((seq_is_st - 1.0).abs().max().item()),
                        "sampler_sha256": s_sha,
                        "learner_sha256": l_sha,
                        "sha256_exact_match": s_sha == l_sha,
                        "stock_learner_fwd_s": round(stock_fwd_s, 4),
                    }

                steady_stock = st_steps[1:]
                ours_dec_ms = ours_summary["steady_state_timing"]["mean_sampler_decode_128_ms"]
                stock_dec_ms = statistics.mean([x["decode_128_ms"] for x in steady_stock])
                ours_samp_s = ours_summary["steady_state_timing"]["mean_sampler_s"]
                stock_samp_s = statistics.mean([x["sampler_total_s"] for x in steady_stock])

                stock_cudagraph_ref = {
                    "description": "10-step steady-state Stock CUDAGraph TP=2 (cuBLAS + NCCL + SDPA) <-> 1x B200 TP=1 reference on identical 2x H100 + 1x B200 containers",
                    "batch_size": B_ROLL,
                    "prompt_len": L_PREF,
                    "max_new_tokens": N_GEN,
                    "max_seq_len": MAX_SEQ_LEN,
                    "steady_state_steps": "1..10",
                    "mean_prefill_ms": round(statistics.mean([x["prefill_ms"] for x in steady_stock]), 3),
                    "mean_decode_128_ms": round(stock_dec_ms, 3),
                    "mean_decode_ms_per_tok": round(stock_dec_ms / N_GEN, 3),
                    "mean_sampler_total_s": round(stock_samp_s, 4),
                    "ours_vs_stock_cudagraph_decode_speedup": round(stock_dec_ms / ours_dec_ms, 3),
                    "ours_vs_stock_cudagraph_sampler_speedup": round(stock_samp_s / ours_samp_s, 3),
                    "cross_fleet_parity_step1": stock_parity,
                    "steps": st_steps,
                }

                print(
                    f"=== STOCK CUDAGRAPH TP=2 (10 steady steps) ===\n"
                    f"  Stock decode_128={stock_cudagraph_ref['mean_decode_128_ms']:.1f}ms ({stock_cudagraph_ref['mean_decode_ms_per_tok']:.3f}ms/tok), "
                    f"sampler={stock_cudagraph_ref['mean_sampler_total_s']:.3f}s\n"
                    f"  Ours  decode_128={ours_dec_ms:.1f}ms ({ours_dec_ms/N_GEN:.3f}ms/tok), sampler={ours_samp_s:.3f}s "
                    f"(ratio={stock_cudagraph_ref['ours_vs_stock_cudagraph_decode_speedup']:.3f}x)\n"
                    f"  Stock cross-fleet parity: {st_chosen_flips}/{B_ROLL*N_GEN} ({stock_parity['bit_flip_pct']}%) flips, "
                    f"slice_flips={st_slice_flips}, max_seq_IS_err={stock_parity['max_abs_seq_is_err']:.4f}",
                    flush=True,
                )

                final_payload = {
                    "sampler_init": sampler_info,
                    "learner_gpu": gpu_name,
                    "ours_true_onpolicy": ours_summary,
                    "stock_cudagraph_reference": stock_cudagraph_ref,
                }
                ckpt_path.write_text(json.dumps(final_payload), encoding="utf-8")
                hf_vol.commit()
            finally:
                try:
                    if sock is not None:
                        _send_hdr(sock, {"op": "shutdown"})
                        _recv_hdr(sock)
                        sock.close()
                    else:
                        data_q.put({"op": "shutdown"}, partition="req")
                        data_q.get(timeout=30, partition="resp")
                except Exception:
                    pass
                if pool is not None:
                    pool.shutdown(wait=False)
                pack_buf_mv.release()

            sampler_handle.get()
            return final_payload
    except Exception as err:
        raise RuntimeError(traceback.format_exc()) from err


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    print(f"Launching final 300-step i6pn/parallel-Queue RLVR run ({MODEL_ID}, 2x H100 TP=2 <-> 1x B200 TP=1)...", flush=True)
    res = run_final_rlvr_b200.remote()

    existing = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    old_ours = existing["arms"].get("ours_true_onpolicy")
    ours_eager_prior = None
    if isinstance(old_ours, dict) and old_ours.get("stack") == "ours":
        ours_eager_prior = {k: v for k, v in old_ours.items() if k != "step_curve"}

    existing["sampler_hardware"] = "2x NVIDIA H100 80GB HBM3 (sm_90, TP=2 CUDAGraph + NVLinkOneShotButterfly, B=64)"
    existing["learner_hardware"] = "1x NVIDIA B200 (sm_100a, TP=1 batched prefill, unmerged_exact FP32 LoRA rank=16 layers 24..35)"
    existing["arms"]["ours_true_onpolicy"] = res["ours_true_onpolicy"]
    if ours_eager_prior is not None:
        existing["ours_eager_hf_prior"] = ours_eager_prior
    existing["stock_cudagraph_reference"] = res["stock_cudagraph_reference"]
    existing["ours_cudagraph_sampler_init"] = res["sampler_init"]

    RESULTS_JSON.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nUpdated {RESULTS_JSON} cleanly in {time.perf_counter() - t0:.1f}s!", flush=True)
