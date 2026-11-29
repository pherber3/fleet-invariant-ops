"""CPU unit tests for `CUDAGraphTPQwen3Engine` (merged-N parity, TP=1/2/4, decode==prefill, LoRA folding & autograd)."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
import torch

from fleet_invariant_ops.collectives.canonical_allreduce import canonical_butterfly_fold_slabs
from fleet_invariant_ops.collectives.cudagraph_tp_decode import (
    CUDAGraphTPQwen3Engine,
    Qwen3EngineConfig,
    _bfly_gemm,
    _lora_fold_weight_inplace,
)
from tests._helpers import bit_equal

_COMPACT_ENG_KWARGS: dict[str, Any] = {
    "device": "cpu",
    "dtype": torch.bfloat16,
    "max_batch_size": 4,
    "max_seq_len": 32,
    "n_slabs_col": 2,
    "n_slabs_mlp": 2,
    "n_slabs_row": 8,
    "block_k": 4,
    "page_size": 8,
}


def _make_compact_qwen3_state(cfg: Qwen3EngineConfig, seed: int = 20261129) -> dict[str, torch.Tensor]:
    """Create a deterministic compact Qwen3 state dict for fast CPU parity testing."""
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


def _simulate_tp_decode_step(
    engines: list[CUDAGraphTPQwen3Engine],
    input_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    kv_start: torch.Tensor,
) -> torch.Tensor:
    """
    Single-process CPU simulation of multi-rank TP decode (`TP in {2, 4}`) using exact
    butterfly folding across ranks' FP32 RowParallel partials (matches NVLinkOneShotButterfly).
    """
    from fleet_invariant_ops.collectives.cudagraph_tp_decode import (
        _batched_bi_flashdecode_fwd,
        _qkv_norm_rope_scatter_fwd,
    )
    from fleet_invariant_ops.reductions import (
        batch_invariant_log_softmax,
        batch_invariant_rmsnorm,
        batch_invariant_swiglu,
    )

    tp = len(engines)
    B, T = input_ids.shape
    e0 = engines[0]
    for e in engines:
        e.ensure_kv_cache(B)

    xs = [torch.nn.functional.embedding(input_ids, e.embed_weight) for e in engines]

    for l_idx in range(e0.n_layers):
        o_partials: list[torch.Tensor] = []
        o_h_locals: list[torch.Tensor] = []
        for r, e in enumerate(engines):
            assert e.k_cache is not None and e.v_cache is not None
            h = batch_invariant_rmsnorm(xs[r], e.in_norms[l_idx], eps=e.rms_norm_eps)
            qkv = e._forward_col_proj_nograd(
                h.reshape(B * T, e.hidden_size),
                l_idx,
                "qkv",
                e.n_slabs_col,
            ).view(B, T, -1)
            q_rot = _qkv_norm_rope_scatter_fwd(
                qkv,
                e.q_norms[l_idx],
                e.k_norms[l_idx],
                e.cos_table,
                e.sin_table,
                pos_ids,
                kv_start,
                e.k_cache[l_idx, :B],
                e.v_cache[l_idx, :B],
                e.n_heads_local,
                e.n_kv_heads_local,
                e.head_dim,
                e.rms_norm_eps,
            )
            attn_out, _ = _batched_bi_flashdecode_fwd(
                q_rot,
                e.k_cache[l_idx, :B],
                e.v_cache[l_idx, :B],
                pos_ids,
                kv_start,
                page_size=e.page_size,
                save_lse=False,
            )
            o_part, o_h_loc = e._row_parallel_local_partials_nograd(
                attn_out.reshape(B * T, e.q_dim_local),
                l_idx,
                "o",
            )
            o_partials.append(o_part)
            if o_h_loc is not None:
                o_h_locals.append(o_h_loc)

        o_base_f32 = canonical_butterfly_fold_slabs(torch.stack(o_partials, dim=0), out_dtype=torch.float32)
        o_h_glob = (
            canonical_butterfly_fold_slabs(torch.stack(o_h_locals, dim=0), out_dtype=torch.float32)
            if o_h_locals
            else None
        )
        o_red = e0._finish_row_parallel_from_reduced_nograd(
            o_base_f32, o_h_glob, l_idx, "o", out_dtype=e0.dtype
        ).view(B, T, e0.hidden_size)
        xs = [xs[r] + o_red for r in range(tp)]

        d_partials: list[torch.Tensor] = []
        d_h_locals: list[torch.Tensor] = []
        for r, e in enumerate(engines):
            h2 = batch_invariant_rmsnorm(xs[r], e.post_norms[l_idx], eps=e.rms_norm_eps)
            gu = e._forward_col_proj_nograd(
                h2.reshape(B * T, e.hidden_size),
                l_idx,
                "gate_up",
                e.n_slabs_mlp,
            ).view(B, T, 2 * e.i_local)
            act = batch_invariant_swiglu(gu)
            d_part, d_h_loc = e._row_parallel_local_partials_nograd(
                act.reshape(B * T, e.i_local),
                l_idx,
                "down",
            )
            d_partials.append(d_part)
            if d_h_loc is not None:
                d_h_locals.append(d_h_loc)

        d_base_f32 = canonical_butterfly_fold_slabs(torch.stack(d_partials, dim=0), out_dtype=torch.float32)
        d_h_glob = (
            canonical_butterfly_fold_slabs(torch.stack(d_h_locals, dim=0), out_dtype=torch.float32)
            if d_h_locals
            else None
        )
        d_red = e0._finish_row_parallel_from_reduced_nograd(
            d_base_f32, d_h_glob, l_idx, "down", out_dtype=e0.dtype
        ).view(B, T, e0.hidden_size)
        xs = [xs[r] + d_red for r in range(tp)]

    x_norm = batch_invariant_rmsnorm(xs[0], e0.final_norm_weight, eps=e0.rms_norm_eps)
    logits = _bfly_gemm(
        x_norm.reshape(B * T, e0.hidden_size),
        e0.lm_head_weight,
        n_local_slabs=1,
        out_dtype=e0.dtype,
        block_k=e0.block_k,
    ).view(B, T, e0.vocab_size)
    return batch_invariant_log_softmax(logits, dim=-1, half_to_float=True)


def _simulate_tp_rollout_logprobs(
    engines: list[CUDAGraphTPQwen3Engine],
    full_ids: torch.Tensor,
    prompt_len: int,
    max_new: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Simulate `TP`-sharded prefix prefill (`0 .. prompt_len - 2`) + `max_new` `T = 1` decode steps."""
    B = full_ids.shape[0]
    kv_start = CUDAGraphTPQwen3Engine._kv_start_from_attention_mask(attention_mask, B, torch.device("cpu"))
    if prompt_len > 1:
        _ = _simulate_tp_decode_step(
            engines,
            full_ids[:, : prompt_len - 1],
            torch.zeros((B,), dtype=torch.int32),
            kv_start,
        )
    return torch.stack(
        [
            _simulate_tp_decode_step(
                engines,
                full_ids[:, prompt_len - 1 + s : prompt_len + s],
                torch.full((B,), prompt_len - 1 + s, dtype=torch.int32),
                kv_start,
            )[:, 0, :]
            for s in range(max_new)
        ],
        dim=1,
    )


def test_merged_n_qkv_and_gateup_slab_parity() -> None:
    """Merged-N QKV & GateUp GEMMs must be 0-bit identical to separate projections across TP=1, 2, 4."""
    gen = torch.Generator(device="cpu").manual_seed(101)
    M, K = 5, 64
    N_q, N_k, N_v = 64, 32, 32
    ffn_dim = 128

    x = torch.randn((M, K), generator=gen, dtype=torch.bfloat16)
    wq = torch.randn((N_q, K), generator=gen, dtype=torch.bfloat16)
    wk = torch.randn((N_k, K), generator=gen, dtype=torch.bfloat16)
    wv = torch.randn((N_v, K), generator=gen, dtype=torch.bfloat16)
    wgate = torch.randn((ffn_dim, K), generator=gen, dtype=torch.bfloat16)
    wup = torch.randn((ffn_dim, K), generator=gen, dtype=torch.bfloat16)

    q_sep = _bfly_gemm(x, wq, n_local_slabs=4, out_dtype=torch.bfloat16, block_k=8)
    k_sep = _bfly_gemm(x, wk, n_local_slabs=4, out_dtype=torch.bfloat16, block_k=8)
    v_sep = _bfly_gemm(x, wv, n_local_slabs=4, out_dtype=torch.bfloat16, block_k=8)
    qkv_merged = _bfly_gemm(x, torch.cat([wq, wk, wv], dim=0), n_local_slabs=4, out_dtype=torch.bfloat16, block_k=8)

    assert torch.equal(qkv_merged[:, :N_q], q_sep)
    assert torch.equal(qkv_merged[:, N_q : N_q + N_k], k_sep)
    assert torch.equal(qkv_merged[:, N_q + N_k :], v_sep)

    # Sharded merged QKV across TP = 2 and TP = 4 must match TP = 1 slices bit-for-bit
    for tp in (2, 4):
        nq_l, nk_l, nv_l = N_q // tp, N_k // tp, N_v // tp
        qs, ks, vs = [], [], []
        for r in range(tp):
            w_sh = torch.cat(
                [
                    wq[r * nq_l : (r + 1) * nq_l],
                    wk[r * nk_l : (r + 1) * nk_l],
                    wv[r * nv_l : (r + 1) * nv_l],
                ],
                dim=0,
            )
            out_sh = _bfly_gemm(x, w_sh, n_local_slabs=4, out_dtype=torch.bfloat16, block_k=8)
            qs.append(out_sh[:, :nq_l])
            ks.append(out_sh[:, nq_l : nq_l + nk_l])
            vs.append(out_sh[:, nq_l + nk_l :])
        assert torch.equal(torch.cat(qs, dim=1), q_sep)
        assert torch.equal(torch.cat(ks, dim=1), k_sep)
        assert torch.equal(torch.cat(vs, dim=1), v_sep)

    # Merged GateUp vs separate Gate and Up
    gate_sep = _bfly_gemm(x, wgate, n_local_slabs=2, out_dtype=torch.bfloat16, block_k=8)
    up_sep = _bfly_gemm(x, wup, n_local_slabs=2, out_dtype=torch.bfloat16, block_k=8)
    gu_merged = _bfly_gemm(x, torch.cat([wgate, wup], dim=0), n_local_slabs=2, out_dtype=torch.bfloat16, block_k=8)
    assert torch.equal(gu_merged[:, :ffn_dim], gate_sep)
    assert torch.equal(gu_merged[:, ffn_dim:], up_sep)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_16slab_row_parallel_tp_butterfly_parity(tp_size: int) -> None:
    """16-slab RowParallel butterfly tree must match bit-for-bit across TP=1, 2, 4."""
    gen = torch.Generator(device="cpu").manual_seed(202 + tp_size)
    M, K, N = 7, 128, 64
    x = torch.randn((M, K), generator=gen, dtype=torch.bfloat16)
    w = torch.randn((N, K), generator=gen, dtype=torch.bfloat16)

    y_tp1 = _bfly_gemm(x, w, n_local_slabs=16, out_dtype=torch.bfloat16, block_k=8)

    k_local = K // tp_size
    n_local = 16 // tp_size
    partials = []
    for r in range(tp_size):
        x_r = x[:, r * k_local : (r + 1) * k_local]
        w_r = w[:, r * k_local : (r + 1) * k_local]
        partials.append(_bfly_gemm(x_r, w_r, n_local_slabs=n_local, out_dtype=torch.float32, block_k=8))
    y_tp = canonical_butterfly_fold_slabs(torch.stack(partials, dim=0), out_dtype=torch.bfloat16)
    assert bit_equal(y_tp1, y_tp)

    # Also verify `canonical_butterfly_fold_slabs` with N_SLABS=16, 1D bias, and pre-allocated `out=`
    bias = torch.randn((N,), generator=gen, dtype=torch.bfloat16) * 0.05
    y_tp1_b = _bfly_gemm(x, w, n_local_slabs=16, out_dtype=torch.bfloat16, bias=bias, block_k=8)
    slabs_16 = torch.stack(
        [
            _bfly_gemm(
                x[:, s * (K // 16) : (s + 1) * (K // 16)],
                w[:, s * (K // 16) : (s + 1) * (K // 16)],
                n_local_slabs=1,
                out_dtype=torch.float32,
                block_k=8,
            )
            for s in range(16)
        ],
        dim=0,
    )
    out_pre = torch.empty_like(y_tp1_b)
    ret_pre = canonical_butterfly_fold_slabs(slabs_16, bias=bias, out=out_pre)
    assert ret_pre.data_ptr() == out_pre.data_ptr()
    assert bit_equal(out_pre, y_tp1_b)


@pytest.mark.parametrize("use_left_padding", [False, True])
def test_compact_qwen3_decode_vs_prefill_and_tp2_parity(use_left_padding: bool) -> None:
    """
    2-layer compact Qwen3 engine: T=1 autoregressive decode (TP=1 and simulated TP=2)
    must match TP=1 batched prefill with 0 FP32 bit flips, KL=0.0, and identical SHA-256.
    """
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

    eng_tp1 = CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_COMPACT_ENG_KWARGS)
    eng_tp2 = [CUDAGraphTPQwen3Engine(cfg, sd, tp_size=2, rank=r, **_COMPACT_ENG_KWARGS) for r in range(2)]

    B, L_prompt, max_new = 3, 10, 6
    gen = torch.Generator(device="cpu").manual_seed(99)
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, L_prompt), generator=gen, dtype=torch.long)
    if use_left_padding:
        attention_mask = torch.ones((B, L_prompt), dtype=torch.long)
        attention_mask[0, :3] = 0
        attention_mask[2, :1] = 0
        prompt_ids[0, :3] = 0
        prompt_ids[2, :1] = 0
    else:
        attention_mask = None

    # 1. TP=1 autoregressive rollout decode
    full_ids, gen_ids, gen_lps_decode = eng_tp1.generate_rollouts(
        prompt_ids,
        max_new_tokens=max_new,
        temperature=1.0,
        attention_mask=attention_mask,
        seed=1234,
        use_cudagraph=False,
    )

    # 2. TP=1 batched prefill on full [prompt, generated] sequence
    full_mask = (
        torch.cat([attention_mask, torch.ones((B, max_new), dtype=torch.long)], dim=1)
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

    # 3. Simulated TP=2 decode step-by-step on the exact same trajectory must match TP=1 prefill bit-for-bit
    tp2_lps_t = _simulate_tp_rollout_logprobs(eng_tp2, full_ids, L_prompt, max_new, attention_mask=attention_mask)
    assert bit_equal(tp2_lps_t, prefill_lps_all)
    assert _sha256_tensor(tp2_lps_t) == _sha256_tensor(prefill_lps_all)


def test_lora_folding_autograd_and_post_update_parity() -> None:
    """
    Verify:
      1. `forward_prefill_tp1` backpropagates valid finite gradients into LoRA A & B.
      2. After an AdamW update + `apply_lora_deltas_inplace`, static weight `data_ptr()`
         never changes (CUDAGraph-safe), and TP=2 folded decode == TP=1 prefill with 0 flips.
      3. `reset_lora_weights_inplace` restores base weights bit-for-bit.
    """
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
    learner = CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_COMPACT_ENG_KWARGS)
    samplers_tp2 = [CUDAGraphTPQwen3Engine(cfg, sd, tp_size=2, rank=r, **_COMPACT_ENG_KWARGS) for r in range(2)]

    # Record static weight buffer pointers on TP=2 samplers
    ptrs_before = [
        (e.w_qkv[1].data_ptr(), e.w_o[1].data_ptr(), e.w_gate_up[1].data_ptr(), e.w_down[1].data_ptr())
        for e in samplers_tp2
    ]
    base_qkv_snapshot = samplers_tp2[0].w_qkv[1].clone()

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
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, L_prompt), generator=gen, dtype=torch.long)

    # Take one real RL-style policy gradient step so LoRA B becomes nonzero
    full_ids, gen_ids, _ = learner.generate_rollouts(prompt_ids, max_new_tokens=max_new, seed=7, use_cudagraph=False)
    lps = learner.forward_prefill_tp1(
        full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
    )
    chosen_lps = lps.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
    advantages = torch.tensor([[1.0], [-1.0]], dtype=torch.float32)
    loss = -(chosen_lps * advantages).mean()
    opt.zero_grad()
    loss.backward()

    # Every lora_B must receive a nonzero finite gradient on step 0 (lora_B starts at 0 -> grad_B != 0)
    nonzero_b_grads = 0
    for name, mod in learner.lora_adapters.items():
        assert mod.lora_B.grad is not None and torch.isfinite(mod.lora_B.grad).all(), f"Bad grad on {name}.lora_B"
        assert mod.lora_A.grad is not None and torch.isfinite(mod.lora_A.grad).all(), f"Bad grad on {name}.lora_A"
        if mod.lora_B.grad.abs().max().item() > 0.0:
            nonzero_b_grads += 1
    assert nonzero_b_grads == len(learner.lora_adapters)
    opt.step()

    # Export updated LoRA state and fold in-place into TP=2 samplers
    lora_state = learner.export_lora_state(to_cpu=True)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(lora_state)

    # Confirm in-place mutation preserved every static tensor data_ptr (no CUDAGraph invalidation!)
    ptrs_after = [
        (e.w_qkv[1].data_ptr(), e.w_o[1].data_ptr(), e.w_gate_up[1].data_ptr(), e.w_down[1].data_ptr())
        for e in samplers_tp2
    ]
    assert ptrs_before == ptrs_after
    assert not torch.equal(samplers_tp2[0].w_qkv[1], base_qkv_snapshot), "LoRA delta must actually change weights!"

    # Verify post-LoRA-update bit-exact parity: TP=2 folded decode == TP=1 autograd prefill
    with torch.no_grad():
        lps_prefill_after = learner.forward_prefill_tp1(
            full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
        )
        tp2_after = _simulate_tp_rollout_logprobs(samplers_tp2, full_ids, L_prompt, max_new)
    assert bit_equal(tp2_after, lps_prefill_after)
    assert _sha256_tensor(tp2_after) == _sha256_tensor(lps_prefill_after)

    # Verify reset restores base weights bit-for-bit
    samplers_tp2[0].reset_lora_weights_inplace()
    assert torch.equal(samplers_tp2[0].w_qkv[1], base_qkv_snapshot)

    # Also verify standalone `_lora_fold_weight_inplace` sharding equivalence
    base = torch.randn((16, 32), dtype=torch.bfloat16)
    a_mat = torch.randn((4, 32), dtype=torch.float32)
    b_mat = torch.randn((16, 4), dtype=torch.float32)
    full_out = torch.empty_like(base)
    _lora_fold_weight_inplace(base, b_mat, a_mat, 2.0, out=full_out)
    top_out = torch.empty((8, 32), dtype=torch.bfloat16)
    bot_out = torch.empty((8, 32), dtype=torch.bfloat16)
    _lora_fold_weight_inplace(base[:8], b_mat[:8], a_mat, 2.0, out=top_out)
    _lora_fold_weight_inplace(base[8:], b_mat[8:], a_mat, 2.0, out=bot_out)
    assert torch.equal(full_out, torch.cat([top_out, bot_out], dim=0))


def test_unmerged_exact_lora_tp2_decode_vs_tp1_prefill_zero_bit_flips() -> None:
    """
    Verify default `lora_mode="unmerged_exact"`:
      1. Achieves 0 FP32 bit flips between TP=2 autoregressive decode and TP=1 batched prefill
         across all 7 LoRA target modules (`q, k, v, o, gate, up, down`).
      2. Preserves static FP32 LoRA buffer `data_ptr()`s across `apply_lora_deltas_inplace`
         (zero CUDAGraph recaptures) and leaves base weights untouched.
      3. `export_compact_lora_deltas(only_nonzero=True)` ships only nonzero adapters and syncs
         identically to `export_lora_state`.
    """
    import fleet_invariant_ops.collectives as col

    assert col.CUDAGraphTPQwen3Engine is CUDAGraphTPQwen3Engine
    assert col.Qwen3EngineConfig is Qwen3EngineConfig
    assert col.LoRAAdapterParam is not None and col.build_canonical_rope_tables is not None

    all_targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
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
        lora_rank=4,
        lora_alpha=8.0,
        lora_layers=(0, 1),
        lora_target_modules=all_targets,
    )
    assert cfg.lora_mode == "unmerged_exact"

    sd = _make_compact_qwen3_state(cfg, seed=202611)
    learner = CUDAGraphTPQwen3Engine(cfg, sd, tp_size=1, rank=0, **_COMPACT_ENG_KWARGS)
    samplers_tp2 = [CUDAGraphTPQwen3Engine(cfg, sd, tp_size=2, rank=r, **_COMPACT_ENG_KWARGS) for r in range(2)]

    base_qkv_snapshot = samplers_tp2[0].w_qkv[1].clone()
    lora_buf_ptrs_before = [
        {
            k: (b.a_cat.data_ptr(), b.b_group.data_ptr(), b.scale_vec.data_ptr())
            for k, b in e._unmerged_lora_groups.items()
        }
        for e in samplers_tp2
    ]

    lora_params = learner.attach_lora_adapters(
        layer_indices=[0, 1],
        target_modules=all_targets,
        rank=4,
        alpha=8.0,
        seed=71,
    )
    # Before any optimizer step, lora_B is all zeros so only_nonzero=True exports empty dict
    assert learner.export_compact_lora_deltas(only_nonzero=True) == {}
    assert len(learner.export_compact_lora_deltas(only_nonzero=False)) == 3 * len(learner.lora_adapters)

    opt = torch.optim.AdamW(lora_params, lr=3e-2)
    B, L_prompt, max_new = 3, 6, 4
    gen = torch.Generator(device="cpu").manual_seed(91)
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, L_prompt), generator=gen, dtype=torch.long)

    full_ids, gen_ids, base_rollout_lps = learner.generate_rollouts(
        prompt_ids, max_new_tokens=max_new, seed=19, use_cudagraph=False
    )
    lps_step0 = learner.forward_prefill_tp1(
        full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
    )
    assert torch.equal(
        lps_step0.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1).view(torch.uint32),
        base_rollout_lps.view(torch.uint32),
    )

    advantages = torch.tensor([[1.0], [-0.5], [0.75]], dtype=torch.float32)
    loss = -(lps_step0.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1) * advantages).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    compact_deltas = learner.export_compact_lora_deltas(only_nonzero=True)
    assert len(compact_deltas) == 3 * len(learner.lora_adapters)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(compact_deltas)
        assert not e._lora_topology_dirty

    # Static FP32 LoRA buffer pointers and immutable BF16 base weights never change!
    lora_buf_ptrs_after = [
        {
            k: (b.a_cat.data_ptr(), b.b_group.data_ptr(), b.scale_vec.data_ptr())
            for k, b in e._unmerged_lora_groups.items()
        }
        for e in samplers_tp2
    ]
    assert lora_buf_ptrs_before == lora_buf_ptrs_after
    assert torch.equal(samplers_tp2[0].w_qkv[1], base_qkv_snapshot)

    # TP=2 autoregressive decode vs TP=1 batched prefill (both no_grad and autograd): 0 bit flips!
    lps_prefill_grad = learner.forward_prefill_tp1(
        full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
    )
    with torch.no_grad():
        lps_prefill_nograd = learner.forward_prefill_tp1(
            full_ids, return_log_probs=True, logit_slice=slice(L_prompt - 1, L_prompt - 1 + max_new)
        )
        tp2_decode_lps = _simulate_tp_rollout_logprobs(samplers_tp2, full_ids, L_prompt, max_new)

    assert bit_equal(tp2_decode_lps, lps_prefill_nograd)
    assert bit_equal(tp2_decode_lps, lps_prefill_grad.detach())
    assert _sha256_tensor(tp2_decode_lps) == _sha256_tensor(lps_prefill_grad)


def test_unmerged_exact_sub_bf16_ulp_lora_update_and_gradients() -> None:
    """
    HIGH-6 validation:
    At tiny sub-BF16-ULP LoRA magnitude (`|lora_B| = 1e-6`), `folded_ste` quantizes the weight
    delta to 0 (0.0 logprob shift), whereas `unmerged_exact` produces exact non-zero FP32
    logprob shifts, 0-bit TP=2 == TP=1 parity, and exact non-zero `lora_A` & `lora_B` gradients.
    """
    all_targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    base_kwargs: dict[str, Any] = {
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
    cfg_unmerged = Qwen3EngineConfig(**base_kwargs, lora_mode="unmerged_exact")
    cfg_ste = Qwen3EngineConfig(**base_kwargs, lora_mode="folded_ste")
    sd = _make_compact_qwen3_state(cfg_unmerged, seed=2026)

    eng_unmerged = CUDAGraphTPQwen3Engine(cfg_unmerged, sd, tp_size=1, rank=0, **_COMPACT_ENG_KWARGS)
    samplers_tp2 = [CUDAGraphTPQwen3Engine(cfg_unmerged, sd, tp_size=2, rank=r, **_COMPACT_ENG_KWARGS) for r in range(2)]
    eng_ste = CUDAGraphTPQwen3Engine(cfg_ste, sd, tp_size=1, rank=0, **_COMPACT_ENG_KWARGS)

    B, L_prompt, max_new = 2, 6, 4
    gen = torch.Generator(device="cpu").manual_seed(11)
    ids = torch.randint(0, 64, (B, L_prompt + max_new), generator=gen, dtype=torch.long)
    sl = slice(L_prompt - 1, L_prompt - 1 + max_new)

    with torch.no_grad():
        lps_base = eng_unmerged.forward_prefill_tp1(ids, logit_slice=sl)

    eng_unmerged.attach_lora_adapters([1], all_targets, rank=4, alpha=8.0, seed=55)
    eng_ste.attach_lora_adapters([1], all_targets, rank=4, alpha=8.0, seed=55)

    # Set tiny |lora_B| = 1e-6 (well below 0.5 * ULP_bf16(0.03125) = 1.22e-4)
    sign_gen = torch.Generator(device="cpu").manual_seed(123)
    with torch.no_grad():
        for key in eng_unmerged.lora_adapters:
            mod_u = eng_unmerged.lora_adapters[key]
            mod_s = eng_ste.lora_adapters[key]
            signs = torch.where(
                torch.randn(mod_u.lora_B.shape, generator=sign_gen) >= 0,
                torch.tensor(1.0),
                torch.tensor(-1.0),
            )
            tiny_b = signs * 1.0e-6
            mod_u.lora_B.copy_(tiny_b)
            mod_s.lora_B.copy_(tiny_b)

    with torch.no_grad():
        lps_ste = eng_ste.forward_prefill_tp1(ids, logit_slice=sl)
    # Under `folded_ste`, |scale * B @ A| ~ 5e-7 quantizes to 0 -> zero logprob change!
    assert torch.equal(lps_ste, lps_base), "Expected folded_ste to hit BF16 quantization dead-zone at |lora_B|=1e-6"

    # Under `unmerged_exact`, FP32 LoRA delta added before BF16 cast produces exact non-zero logprob shifts
    lps_unmerged = eng_unmerged.forward_prefill_tp1(ids, logit_slice=sl)
    max_shift = float((lps_unmerged.detach() - lps_base).abs().max().item())
    assert max_shift > 1.0e-4, f"Expected non-zero FP32 logprob shift in unmerged_exact, got {max_shift}"

    # Verify exact non-zero FP32 gradients on BOTH lora_A and lora_B at |lora_B| = 1e-6
    target_tokens = ids[:, L_prompt : L_prompt + max_new]
    loss = -lps_unmerged.gather(-1, target_tokens.unsqueeze(-1)).mean()
    loss.backward()
    for name, mod in eng_unmerged.lora_adapters.items():
        assert mod.lora_A.grad is not None and torch.isfinite(mod.lora_A.grad).all(), f"Invalid grad_A on {name}"
        assert mod.lora_B.grad is not None and torch.isfinite(mod.lora_B.grad).all(), f"Invalid grad_B on {name}"
        assert float(mod.lora_A.grad.abs().max().item()) > 0.0, f"Zero grad_A on {name} at |lora_B|=1e-6"
        assert float(mod.lora_B.grad.abs().max().item()) > 0.0, f"Zero grad_B on {name} at |lora_B|=1e-6"

    # And TP=2 decode matches TP=1 prefill to 0 bits even at |lora_B| = 1e-6
    deltas = eng_unmerged.export_compact_lora_deltas(only_nonzero=True)
    for e in samplers_tp2:
        e.apply_lora_deltas_inplace(deltas)
    with torch.no_grad():
        tp2_tiny = _simulate_tp_rollout_logprobs(samplers_tp2, ids, L_prompt, max_new)
    assert bit_equal(tp2_tiny, lps_unmerged.detach())


def test_right_padded_attention_mask_raises_value_error() -> None:
    """HIGH-8: right-padded or non-monotonic `attention_mask` must raise `ValueError` cleanly."""
    cfg = Qwen3EngineConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
    )
    sd = _make_compact_qwen3_state(cfg, seed=5)
    eng = CUDAGraphTPQwen3Engine(
        cfg,
        sd,
        tp_size=1,
        rank=0,
        device="cpu",
        dtype=torch.bfloat16,
        max_batch_size=4,
        max_seq_len=16,
        n_slabs_col=2,
        n_slabs_mlp=2,
        n_slabs_row=8,
        block_k=4,
        page_size=8,
    )
    ids = torch.ones((2, 6), dtype=torch.long)
    right_padded = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    interior_zero = torch.tensor([[0, 1, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.long)

    with pytest.raises(ValueError, match="left-padded"):
        eng.forward_prefill_tp1(ids, attention_mask=right_padded)
    with pytest.raises(ValueError, match="left-padded"):
        eng.prefill_kv_cache(ids, attention_mask=right_padded)
    with pytest.raises(ValueError, match="left-padded"):
        eng.generate_rollouts(ids, max_new_tokens=2, attention_mask=interior_zero, use_cudagraph=False)

    # Valid left-padded mask succeeds cleanly
    valid_left = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.long)
    out = eng.forward_prefill_tp1(ids, attention_mask=valid_left)
    assert out.shape == (2, 6, 64) and torch.isfinite(out).all()
