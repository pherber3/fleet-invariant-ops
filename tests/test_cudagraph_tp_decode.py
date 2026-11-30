"""End-to-end behavioral tests for `CUDAGraphTPQwen3Engine` (TP=1/2 decode==prefill, LoRA sync, autograd)."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from typing import Any, TypeVar

import pytest
import torch

from fleet_invariant_ops.collectives import (
    CUDAGraphTPQwen3Engine,
    Qwen3EngineConfig,
    canonical_butterfly_fold_slabs,
)
from tests._helpers import bit_equal, get_test_device

_T = TypeVar("_T")


def _engine_kwargs(device: torch.device) -> dict[str, Any]:
    return {
        "device": device,
        "dtype": torch.bfloat16,
        "max_batch_size": 4,
        "max_seq_len": 32,
        "n_slabs_col": 2,
        "n_slabs_mlp": 2,
        "n_slabs_row": 4,
        "block_k": 16,
        "page_size": 16,
    }


def _make_compact_qwen3_state(cfg: Qwen3EngineConfig, seed: int = 20261129) -> dict[str, torch.Tensor]:
    """Create a deterministic compact Qwen3 state dict for fast parity testing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    D = cfg.hidden_size
    ffn_dim = cfg.intermediate_size
    H_q = cfg.num_attention_heads
    H_kv = cfg.num_key_value_heads
    D_h = cfg.head_dim
    V = cfg.vocab_size

    def _w(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    def _norm(dim: int) -> torch.Tensor:
        return (1.0 + 0.05 * torch.randn((dim,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w((V, D), scale=0.2),
        "model.norm.weight": _norm(D),
        "lm_head.weight": _w((V, D), scale=0.1),
    }
    for l_idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{l_idx}"
        sd[f"{p}.input_layernorm.weight"] = _norm(D)
        sd[f"{p}.post_attention_layernorm.weight"] = _norm(D)
        sd[f"{p}.self_attn.q_norm.weight"] = _norm(D_h)
        sd[f"{p}.self_attn.k_norm.weight"] = _norm(D_h)
        sd[f"{p}.self_attn.q_proj.weight"] = _w((H_q * D_h, D))
        sd[f"{p}.self_attn.k_proj.weight"] = _w((H_kv * D_h, D))
        sd[f"{p}.self_attn.v_proj.weight"] = _w((H_kv * D_h, D))
        sd[f"{p}.self_attn.o_proj.weight"] = _w((D, H_q * D_h))
        sd[f"{p}.mlp.gate_proj.weight"] = _w((ffn_dim, D))
        sd[f"{p}.mlp.up_proj.weight"] = _w((ffn_dim, D))
        sd[f"{p}.mlp.down_proj.weight"] = _w((D, ffn_dim))
    return sd


def _sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class _ThreadBarrierOneShot:
    """In-process thread-barrier `oneshot` adapter driving real multi-rank `CUDAGraphTPQwen3Engine`."""

    def __init__(
        self,
        rank: int,
        slots: list[torch.Tensor | None],
        barrier: threading.Barrier,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.rank = rank
        self._slots = slots
        self._barrier = barrier
        self.stream = stream

    def allreduce(
        self,
        partial_fp32: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.stream is not None:
            self.stream.synchronize()
        self._slots[self.rank] = partial_fp32.detach().clone()
        self._barrier.wait()
        stacked = torch.stack([t for t in self._slots if t is not None], dim=0)
        res = canonical_butterfly_fold_slabs(stacked, out_dtype=out_dtype)
        if self.stream is not None:
            self.stream.synchronize()
        self._barrier.wait()
        if out is not None:
            out.copy_(res)
            return out
        return res


def _make_tp_engines(
    cfg: Qwen3EngineConfig,
    sd: dict[str, torch.Tensor],
    tp_size: int,
    device: torch.device,
) -> tuple[list[CUDAGraphTPQwen3Engine], threading.Barrier]:
    slots: list[torch.Tensor | None] = [None] * tp_size
    barrier = threading.Barrier(tp_size)
    engines: list[CUDAGraphTPQwen3Engine] = []
    for r in range(tp_size):
        stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        adapter = _ThreadBarrierOneShot(r, slots, barrier, stream=stream)
        engines.append(
            CUDAGraphTPQwen3Engine(cfg, sd, tp_size=tp_size, rank=r, oneshot=adapter, **_engine_kwargs(device))  # type: ignore[arg-type]
        )
    return engines, barrier


def _run_tp_ranks(
    engines: list[CUDAGraphTPQwen3Engine],
    barrier: threading.Barrier,
    fn: Callable[[int, CUDAGraphTPQwen3Engine], _T],
) -> list[_T]:
    tp = len(engines)
    results: list[_T | None] = [None] * tp
    errors: list[BaseException | None] = [None] * tp

    def _worker(r: int) -> None:
        eng = engines[r]
        adapter = eng.oneshot
        stream = getattr(adapter, "stream", None)
        try:
            if eng.device.type == "cuda" and stream is not None:
                with torch.cuda.device(eng.device), torch.cuda.stream(stream):
                    results[r] = fn(r, eng)
                    stream.synchronize()
            else:
                results[r] = fn(r, eng)
        except BaseException as exc:
            errors[r] = exc
            barrier.abort()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp)]
    prev_threads = torch.get_num_threads()
    if engines[0].device.type == "cpu" and prev_threads > 1:
        torch.set_num_threads(1)
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        if engines[0].device.type == "cpu" and prev_threads > 1:
            torch.set_num_threads(prev_threads)
    for err in errors:
        if err is not None:
            raise err
    return [res for res in results if res is not None]


def _tp_prefill_and_decode_logprobs(
    engines: list[CUDAGraphTPQwen3Engine],
    barrier: threading.Barrier,
    full_ids: torch.Tensor,
    prompt_len: int,
    max_new: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute real `prefill_kv_cache(..., compute_logits=True)` + `decode_step_eager` across TP ranks."""
    dev = engines[0].device
    ids_dev = full_ids.to(dev)
    mask_dev = attention_mask.to(dev) if attention_mask is not None else None
    kv_start = (mask_dev == 0).sum(dim=1).to(torch.int32) if mask_dev is not None else None
    B = ids_dev.shape[0]

    def _rank_step(_r: int, eng: CUDAGraphTPQwen3Engine) -> torch.Tensor:
        first_lps = eng.prefill_kv_cache(
            ids_dev[:, :prompt_len],
            attention_mask=mask_dev,
            return_log_probs=True,
            compute_logits=True,
        )
        assert first_lps is not None
        steps = [first_lps[:, 0, :]]
        for s in range(1, max_new):
            pos = torch.full((B,), prompt_len - 1 + s, dtype=torch.int32, device=dev)
            steps.append(
                eng.decode_step_eager(
                    ids_dev[:, prompt_len - 1 + s : prompt_len + s],
                    pos,
                    kv_start_pos=kv_start,
                    return_log_probs=True,
                )
            )
        return torch.stack(steps, dim=1)

    rank_outs = _run_tp_ranks(engines, barrier, _rank_step)
    for r in range(1, len(rank_outs)):
        assert bit_equal(rank_outs[0], rank_outs[r])
    return rank_outs[0]


@pytest.mark.parametrize("use_left_padding", [False, True])
def test_compact_qwen3_decode_vs_prefill_and_tp2_parity(use_left_padding: bool) -> None:
    """
    2-layer compact Qwen3 engine: real `TP=1` and `TP=2` autoregressive decode (`generate_rollouts`,
    `prefill_kv_cache`, `decode_step_eager`, plus `capture_decode_graph` on CUDA) match `TP=1`
    batched prefill with 0 FP32 bit flips and identical SHA-256, while rejecting non-left-padded masks.
    """
    dev = get_test_device()
    cfg = Qwen3EngineConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=96,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        has_qk_norm=True,
    )
    sd = _make_compact_qwen3_state(cfg, seed=777)

    eng_tp1 = CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_engine_kwargs(dev))
    eng_tp2, bar_tp2 = _make_tp_engines(cfg, sd, tp_size=2, device=dev)

    B, L_prompt, max_new = 3, 10, 6
    gen = torch.Generator(device="cpu").manual_seed(99)
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, L_prompt), generator=gen, dtype=torch.long).to(dev)
    if use_left_padding:
        attention_mask = torch.ones((B, L_prompt), dtype=torch.long, device=dev)
        attention_mask[0, :3] = 0
        attention_mask[2, :1] = 0
        prompt_ids[0, :3] = 0
        prompt_ids[2, :1] = 0
    else:
        attention_mask = None

    # 1. TP=1 autoregressive rollout decode vs TP=2 real multi-rank rollout decode
    full_ids, gen_ids, gen_lps_decode = eng_tp1.generate_rollouts(
        prompt_ids,
        max_new_tokens=max_new,
        temperature=1.0,
        attention_mask=attention_mask,
        seed=1234,
        use_cudagraph=(dev.type == "cuda"),
    )

    tp2_rollouts = _run_tp_ranks(
        eng_tp2,
        bar_tp2,
        lambda _r, eng: eng.generate_rollouts(
            prompt_ids,
            max_new_tokens=max_new,
            temperature=1.0,
            attention_mask=attention_mask,
            seed=1234,
            use_cudagraph=False,
        ),
    )
    for r in range(2):
        assert torch.equal(tp2_rollouts[r][0], full_ids)
        assert torch.equal(tp2_rollouts[r][1], gen_ids)
        assert bit_equal(tp2_rollouts[r][2], gen_lps_decode)

    # 2. TP=1 batched prefill on full [prompt, generated] sequence
    full_mask = (
        torch.cat([attention_mask, torch.ones((B, max_new), dtype=torch.long, device=dev)], dim=1)
        if attention_mask is not None
        else None
    )
    prefill_lps_all = eng_tp1.forward_prefill_tp1(
        full_ids,
        attention_mask=full_mask,
        return_log_probs=True,
        logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new),
    )
    gen_lps_prefill = prefill_lps_all.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)

    assert bit_equal(gen_lps_decode, gen_lps_prefill)
    assert _sha256_tensor(gen_lps_decode) == _sha256_tensor(gen_lps_prefill)

    # 3. Real TP=2 `prefill_kv_cache(..., compute_logits=True)` + `decode_step_eager` full-vocab parity
    tp2_lps_all = _tp_prefill_and_decode_logprobs(
        eng_tp2, bar_tp2, full_ids, L_prompt, max_new, attention_mask=attention_mask
    )
    assert bit_equal(tp2_lps_all, prefill_lps_all)
    assert _sha256_tensor(tp2_lps_all) == _sha256_tensor(prefill_lps_all)

    # 4. On CUDA, verify explicit `capture_decode_graph` + `decode_step_captured` parity
    if dev.type == "cuda":
        kv_start = (attention_mask == 0).sum(dim=1).to(torch.int32) if attention_mask is not None else None
        eng_tp1.capture_decode_graph(batch_size=B, return_log_probs=True)
        eng_tp1.prefill_kv_cache(prompt_ids, attention_mask=attention_mask, compute_logits=False)
        pos_next = torch.full((B,), L_prompt, dtype=torch.int32, device=dev)
        cap_out = eng_tp1.decode_step_captured(full_ids[:, L_prompt : L_prompt + 1], pos_next, kv_start_pos=kv_start)
        assert bit_equal(cap_out, prefill_lps_all[:, 1, :])

    # 5. Right-padded or non-monotonic `attention_mask` raises `ValueError` cleanly
    if not use_left_padding:
        bad_ids = torch.ones((2, 6), dtype=torch.long, device=dev)
        right_padded = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long, device=dev)
        interior_zero = torch.tensor([[0, 1, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.long, device=dev)
        with pytest.raises(ValueError, match="left-padded"):
            eng_tp1.forward_prefill_tp1(bad_ids, attention_mask=right_padded)
        with pytest.raises(ValueError, match="left-padded"):
            eng_tp1.prefill_kv_cache(bad_ids, attention_mask=right_padded)
        with pytest.raises(ValueError, match="left-padded"):
            eng_tp1.generate_rollouts(bad_ids, max_new_tokens=2, attention_mask=interior_zero, use_cudagraph=False)


def test_lora_folding_autograd_and_post_update_parity() -> None:
    """
    Verify `lora_mode="folded_ste"`:
      1. `forward_prefill_tp1` backpropagates finite non-zero gradients into LoRA A & B.
      2. After an AdamW update + `apply_lora_deltas_inplace`, real `TP=2` decode shifts away
         from base outputs and matches `TP=1` prefill with 0 bit flips.
      3. `reset_lora_weights_inplace` restores pre-LoRA `TP=2` decode outputs bit-for-bit.
    """
    dev = get_test_device()
    cfg = Qwen3EngineConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        has_qk_norm=True,
        lora_mode="folded_ste",
    )
    sd = _make_compact_qwen3_state(cfg, seed=2026)
    learner = CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_engine_kwargs(dev))
    samplers_tp2, bar_tp2 = _make_tp_engines(cfg, sd, tp_size=2, device=dev)

    lora_params = learner.attach_lora_adapters(
        layer_indices=[1],
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        rank=4,
        alpha=8.0,
        seed=55,
    )
    opt = torch.optim.AdamW(lora_params, lr=5e-2)

    B, L_prompt, max_new = 2, 6, 4
    gen = torch.Generator(device="cpu").manual_seed(33)
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, L_prompt), generator=gen, dtype=torch.long).to(dev)

    full_ids, gen_ids, _ = learner.generate_rollouts(prompt_ids, max_new_tokens=max_new, seed=7, use_cudagraph=False)
    base_tp2_lps = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)

    lps = learner.forward_prefill_tp1(
        full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
    )
    assert bit_equal(base_tp2_lps, lps.detach())

    chosen_lps = lps.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
    advantages = torch.tensor([[1.0], [-1.0]], dtype=torch.float32, device=dev)
    loss = -(chosen_lps * advantages).mean()
    opt.zero_grad()
    loss.backward()

    nonzero_b_grads = 0
    for name, mod in learner.lora_adapters.items():
        assert mod.lora_B.grad is not None and torch.isfinite(mod.lora_B.grad).all(), f"Bad grad on {name}.lora_B"
        assert mod.lora_A.grad is not None and torch.isfinite(mod.lora_A.grad).all(), f"Bad grad on {name}.lora_A"
        if mod.lora_B.grad.abs().max().item() > 0.0:
            nonzero_b_grads += 1
    assert nonzero_b_grads == len(learner.lora_adapters)
    opt.step()

    lora_state = learner.export_lora_state(to_cpu=True)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(lora_state)

    with torch.no_grad():
        lps_prefill_after = learner.forward_prefill_tp1(
            full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
        )
    tp2_after = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)

    assert not torch.equal(tp2_after, base_tp2_lps), "LoRA delta must alter decode log-probs!"
    assert bit_equal(tp2_after, lps_prefill_after)
    assert _sha256_tensor(tp2_after) == _sha256_tensor(lps_prefill_after)

    for e in samplers_tp2:
        e.reset_lora_weights_inplace()
    tp2_reset = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)
    assert bit_equal(tp2_reset, base_tp2_lps)


def test_unmerged_exact_lora_tp2_decode_vs_tp1_prefill_zero_bit_flips() -> None:
    """
    Verify default `lora_mode="unmerged_exact"` end-to-end:
      1. Sub-BF16-ULP (`|lora_B| = 1e-6`) updates produce exact non-zero FP32 log-prob shifts,
         finite non-zero `lora_A` & `lora_B` gradients, and 0-bit `TP=2` == `TP=1` parity
         (unlike `folded_ste`, which hits the BF16 quantization dead-zone).
      2. Real `TP=2` decode (including fused `[M, D + R_tot]` single-AllReduce on `o_proj`/`down_proj`)
         matches `TP=1` prefill to 0 bits across same-rank updates, rank-expansion (`rank=4 -> 8`),
         `export_compact_lora_deltas(only_nonzero=True)`, and `reset_lora_weights_inplace`.
    """
    dev = get_test_device()
    all_targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    base_cfg_kwargs: dict[str, Any] = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "has_qk_norm": True,
    }
    cfg = Qwen3EngineConfig(
        **base_cfg_kwargs,
        lora_rank=4,
        lora_alpha=8.0,
        lora_layers=(0, 1),
        lora_target_modules=all_targets,
    )
    assert cfg.lora_mode == "unmerged_exact"

    sd = _make_compact_qwen3_state(cfg, seed=202611)
    learner = CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_engine_kwargs(dev))
    samplers_tp2, bar_tp2 = _make_tp_engines(cfg, sd, tp_size=2, device=dev)
    sampler_tp1_cuda = (
        CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_engine_kwargs(dev)) if dev.type == "cuda" else None
    )

    lora_params = learner.attach_lora_adapters(
        layer_indices=[0, 1],
        target_modules=all_targets,
        rank=4,
        alpha=8.0,
        seed=71,
    )
    assert learner.export_compact_lora_deltas(only_nonzero=True) == {}
    assert len(learner.export_compact_lora_deltas(only_nonzero=False)) == 3 * len(learner.lora_adapters)

    B, L_prompt, max_new = 3, 6, 4
    sl = slice(L_prompt - 1, L_prompt - 1 + max_new)
    gen = torch.Generator(device="cpu").manual_seed(91)
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, L_prompt), generator=gen, dtype=torch.long).to(dev)

    full_ids, gen_ids, base_rollout_lps = learner.generate_rollouts(
        prompt_ids, max_new_tokens=max_new, seed=19, use_cudagraph=False
    )
    with torch.no_grad():
        lps_base = learner.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)
    assert bit_equal(lps_base.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1), base_rollout_lps)
    if sampler_tp1_cuda is not None:
        sampler_tp1_cuda.capture_decode_graph(batch_size=B, return_log_probs=True)

    # 1. Sub-BF16-ULP (`|lora_B| = 1e-6`) exactness, gradients, and TP=2 parity vs `folded_ste` dead-zone
    cfg_ste = Qwen3EngineConfig(**base_cfg_kwargs, lora_mode="folded_ste")
    eng_ste = CUDAGraphTPQwen3Engine(cfg_ste, sd, tp_size=1, rank=0, **_engine_kwargs(dev))
    eng_ste.attach_lora_adapters([0, 1], all_targets, rank=4, alpha=8.0, seed=71)

    sign_gen = torch.Generator(device="cpu").manual_seed(123)
    with torch.no_grad():
        for key in learner.lora_adapters:
            mod_u = learner.lora_adapters[key]
            mod_s = eng_ste.lora_adapters[key]
            signs = torch.where(
                torch.randn(mod_u.lora_B.shape, generator=sign_gen) >= 0,
                torch.tensor(1.0),
                torch.tensor(-1.0),
            ).to(device=dev, dtype=mod_u.lora_B.dtype)
            tiny_b = signs * 1.0e-6
            mod_u.lora_B.copy_(tiny_b)
            mod_s.lora_B.copy_(tiny_b)

    with torch.no_grad():
        lps_ste_tiny = eng_ste.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)
    assert torch.equal(lps_ste_tiny, lps_base)

    lps_tiny = learner.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)
    assert float((lps_tiny.detach() - lps_base).abs().max().item()) > 1.0e-4

    loss_tiny = -lps_tiny.gather(-1, gen_ids.unsqueeze(-1)).mean()
    loss_tiny.backward()
    for name, mod in learner.lora_adapters.items():
        assert mod.lora_A.grad is not None and torch.isfinite(mod.lora_A.grad).all(), f"Invalid grad_A on {name}"
        assert mod.lora_B.grad is not None and torch.isfinite(mod.lora_B.grad).all(), f"Invalid grad_B on {name}"
        assert float(mod.lora_A.grad.abs().max().item()) > 0.0
        assert float(mod.lora_B.grad.abs().max().item()) > 0.0

    tiny_deltas = learner.export_compact_lora_deltas(only_nonzero=True)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(tiny_deltas)
    tp2_tiny = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)
    assert bit_equal(tp2_tiny, lps_tiny.detach())

    # 2. Full RL AdamW step + same-rank in-place sync
    opt = torch.optim.AdamW(lora_params, lr=3e-2)
    opt.zero_grad()
    lps_step = learner.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)
    advantages = torch.tensor([[1.0], [-0.5], [0.75]], dtype=torch.float32, device=dev)
    loss = -(lps_step.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1) * advantages).mean()
    loss.backward()
    opt.step()

    compact_deltas = learner.export_compact_lora_deltas(only_nonzero=True)
    assert len(compact_deltas) == 3 * len(learner.lora_adapters)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(compact_deltas)

    lps_prefill_grad = learner.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)
    with torch.no_grad():
        lps_prefill_nograd = learner.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)
    tp2_decode_lps = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)

    assert bit_equal(tp2_decode_lps, lps_prefill_nograd)
    assert bit_equal(tp2_decode_lps, lps_prefill_grad.detach())
    assert _sha256_tensor(tp2_decode_lps) == _sha256_tensor(lps_prefill_grad)

    if sampler_tp1_cuda is not None:
        sampler_tp1_cuda.apply_lora_deltas_inplace(compact_deltas)
        sampler_tp1_cuda.prefill_kv_cache(full_ids[:, :L_prompt], compute_logits=False)
        pos_next = torch.full((B,), L_prompt, dtype=torch.int32, device=dev)
        cap_same = sampler_tp1_cuda.decode_step_captured(full_ids[:, L_prompt : L_prompt + 1], pos_next)
        assert bit_equal(cap_same, lps_prefill_nograd[:, 1, :])

    # 3. Rank-expansion (`rank=4 -> rank=8`) via `apply_lora_deltas_inplace` + reset back to base
    cfg_r8 = Qwen3EngineConfig(
        **base_cfg_kwargs,
        lora_rank=8,
        lora_alpha=16.0,
        lora_layers=(0, 1),
        lora_target_modules=all_targets,
    )
    learner_r8 = CUDAGraphTPQwen3Engine(cfg_r8, sd, tp_size=1, rank=0, **_engine_kwargs(dev))
    learner_r8.attach_lora_adapters([0, 1], all_targets, rank=8, alpha=16.0, seed=99)
    r8_gen = torch.Generator(device="cpu").manual_seed(404)
    with torch.no_grad():
        for mod in learner_r8.lora_adapters.values():
            b_init = (torch.rand(mod.lora_B.shape, generator=r8_gen, dtype=torch.float32) * 0.04 - 0.02).to(
                device=dev, dtype=mod.lora_B.dtype
            )
            mod.lora_B.copy_(b_init)
        lps_r8_ref = learner_r8.forward_prefill_tp1(full_ids, return_log_probs=True, logit_slice=sl)

    r8_deltas = learner_r8.export_compact_lora_deltas(only_nonzero=True)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(r8_deltas)
    tp2_r8_lps = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)
    assert bit_equal(tp2_r8_lps, lps_r8_ref)

    if sampler_tp1_cuda is not None:
        sampler_tp1_cuda.apply_lora_deltas_inplace(r8_deltas)
        sampler_tp1_cuda.prefill_kv_cache(full_ids[:, :L_prompt], compute_logits=False)
        pos_next = torch.full((B,), L_prompt, dtype=torch.int32, device=dev)
        cap_r8 = sampler_tp1_cuda.decode_step_captured(full_ids[:, L_prompt : L_prompt + 1], pos_next)
        assert bit_equal(cap_r8, lps_r8_ref[:, 1, :])

    for e in samplers_tp2:
        e.reset_lora_weights_inplace()
    tp2_reset = _tp_prefill_and_decode_logprobs(samplers_tp2, bar_tp2, full_ids, L_prompt, max_new)
    assert bit_equal(tp2_reset, lps_base)
