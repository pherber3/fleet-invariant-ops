"""
End-to-end behavioral tests for Tensor-Core Fleet-Invariant SWA (`swa_forward`,
`SWARingKVCache`) and `TwoSweepChunkedSWATrainer`.

Verifies:
  1. Batch invariance (`B = 1..64`) and numerical parity against an independent eager
     sliding-window softmax oracle (with and without attention `sinks`, sequential and
     fixed-slab Split-KV modes).
  2. Zero-bit-flip (`0` raw `uint16` flips) parity between full prefill, irregular
     chunked prefill, and 1-token `(W/64)+1` physical ring-buffer decode across both the
     `W = 1024` window onset and the `17`-page (`1,088`-slot) ring wrap-around boundary.
  3. Exact Two-Sweep Chunked SWA Training: `0` forward bit flips (monolithic-identical
     logprobs, `KL = 0.0`), `0` replayed halo tokens, `0` extra wire bytes, and 100%
     untruncated full-sequence BPTT gradients matching monolithic autograd across all
     parameters and inputs (including `C >= W`, `C < W`, non-divisible `S`, `sinks`, and
     MLP blocks), contrasting against naive `R = W` bounded replay which diverges for `L > 1`.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from fleet_invariant_ops.ops import set_batch_invariant_mode
from fleet_invariant_ops.swa import (
    SWARingKVCache,
    SWAStackModel,
    TwoSweepChunkedSWATrainer,
    swa_forward,
    swa_ring_num_pages,
)
from tests._helpers import bit_flips as _u16_flips
from tests._helpers import get_test_device

DEVICE = get_test_device()


def _eager_swa_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent FP64 math oracle for causal sliding-window GQA (+ optional per-head sinks)."""
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    T = k.shape[2]
    G = H_q // H_kv
    qf = q.detach().double()
    kf = k.detach().double()[:, :, None, :, :].expand(B, H_kv, G, T, D).reshape(B, H_q, T, D)
    vf = v.detach().double()[:, :, None, :, :].expand(B, H_kv, G, T, D).reshape(B, H_q, T, D)
    q_pos = torch.arange(T - S, T, device=q.device)
    k_pos = torch.arange(T, device=q.device)
    valid = (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] > (q_pos[:, None] - window_size))
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
    if sinks is not None:
        sk = sinks.detach().double().view(1, H_q, 1, 1).expand(B, H_q, S, 1)
        probs = torch.softmax(torch.cat([scores, sk], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).float()


@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("slab_pages", [0, 4])
def test_swa_batch_invariance_and_oracle_accuracy(use_sinks: bool, slab_pages: int) -> None:
    """Verify 0 raw uint16 bit flips across B=1..64 and tight numerical parity vs FP64 oracle."""
    gen = torch.Generator(device="cpu").manual_seed(20261216 + int(use_sinks) * 7 + slab_pages)
    B_max = 64
    H_q, H_kv, S, D = 4, 2, 192, 16
    W = 128

    q_full = torch.randn((B_max, H_q, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    k_full = torch.randn((B_max, H_kv, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    v_full = torch.randn((B_max, H_kv, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    sinks = (
        torch.randn((H_q,), generator=gen, dtype=torch.float32).to(DEVICE) * 0.5
        if use_sinks
        else None
    )

    out_64 = swa_forward(q_full, k_full, v_full, window_size=W, sinks=sinks, slab_pages=slab_pages)
    for B in (1, 3, 8, 17, 64):
        out_b = swa_forward(
            q_full[:B].contiguous(),
            k_full[:B].contiguous(),
            v_full[:B].contiguous(),
            window_size=W,
            sinks=sinks,
            slab_pages=slab_pages,
        )
        assert _u16_flips(out_b, out_64[:B]) == 0, f"Batch invariance violated at B={B}"

    oracle = _eager_swa_oracle(q_full[:4], k_full[:4], v_full[:4], window_size=W, sinks=sinks)
    max_err = (out_64[:4].float() - oracle).abs().max().item()
    assert max_err < 2.5e-2, f"SWA diverged from FP64 oracle: max_err={max_err}"


@pytest.mark.parametrize("use_sinks", [False, True])
@pytest.mark.parametrize("slab_pages", [0, 4])
def test_swa_ring_decode_matches_irregular_chunked_and_full_prefill_past_1024(
    use_sinks: bool, slab_pages: int
) -> None:
    """
    Verify 0 raw uint16 bit flips between:
      - Full prefill (S = 1152 > W = 1024)
      - Irregular chunked prefill ([333, 277, 193, 349] = 1152) through 17-page SWARingKVCache
      - 1-token ring-buffer decode crossing both W = 1024 and ring wraparound at 1,088 slots
    plus full from-scratch 1-token ring decode across multiple wraparounds at W = 128.
    """
    gen = torch.Generator(device="cpu").manual_seed(20261217 + int(use_sinks) * 13 + slab_pages)

    # 1. Past W = 1024 with N_ring = (1024 // 64) + 1 = 17 physical pages (1,088 slots)
    W = 1024
    assert swa_ring_num_pages(W) == 17
    B, H_q, H_kv, S, D = 1, 2, 1, 1152, 16
    q = torch.randn((B, H_q, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    k = torch.randn((B, H_kv, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    v = torch.randn((B, H_kv, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    sinks = (
        torch.randn((H_q,), generator=gen, dtype=torch.float32).to(DEVICE) * 0.75
        if use_sinks
        else None
    )

    out_full = swa_forward(q, k, v, window_size=W, sinks=sinks, slab_pages=slab_pages)

    # Irregular chunked prefill through SWARingKVCache
    cache_chunk = SWARingKVCache(B, H_kv, W, D, dtype=torch.bfloat16, device=DEVICE)
    chunk_lens = [333, 277, 193, 349]
    assert sum(chunk_lens) == S
    chunk_outs = []
    pos = 0
    for clen in chunk_lens:
        o_c = cache_chunk.forward_chunk(
            q[:, :, pos : pos + clen, :],
            k[:, :, pos : pos + clen, :],
            v[:, :, pos : pos + clen, :],
            sinks=sinks,
            slab_pages=slab_pages,
        )
        chunk_outs.append(o_c)
        pos += clen
    out_chunked = torch.cat(chunk_outs, dim=2)
    assert _u16_flips(out_chunked, out_full) == 0, "Irregular chunked prefill != full prefill"

    # Prefill up to 1000 then 1-token ring-buffer decode across W=1024 and ring wraparound 1088..1151
    cache_dec = SWARingKVCache(B, H_kv, W, D, dtype=torch.bfloat16, device=DEVICE)
    pref_len = 1000
    _ = cache_dec.forward_chunk(
        q[:, :, :pref_len, :],
        k[:, :, :pref_len, :],
        v[:, :, :pref_len, :],
        sinks=sinks,
        slab_pages=slab_pages,
    )
    dec_outs = []
    for t in range(pref_len, S):
        o_t = cache_dec.forward_chunk(
            q[:, :, t : t + 1, :],
            k[:, :, t : t + 1, :],
            v[:, :, t : t + 1, :],
            sinks=sinks,
            slab_pages=slab_pages,
        )
        dec_outs.append(o_t)
    out_dec_tail = torch.cat(dec_outs, dim=2)
    assert _u16_flips(out_dec_tail, out_full[:, :, pref_len:, :]) == 0, (
        "1-token 17-page ring decode != full prefill across W=1024 & 1088-slot wraparound"
    )

    # 2. Full from-scratch 1-token ring decode wrapping a 3-page (192-slot) ring buffer for W=128
    W_s = 128
    S_s = 260
    assert swa_ring_num_pages(W_s) == 3
    q_s = torch.randn((2, 4, S_s, 16), generator=gen).to(torch.bfloat16).to(DEVICE)
    k_s = torch.randn((2, 2, S_s, 16), generator=gen).to(torch.bfloat16).to(DEVICE)
    v_s = torch.randn((2, 2, S_s, 16), generator=gen).to(torch.bfloat16).to(DEVICE)
    sk_s = torch.randn((4,), generator=gen, dtype=torch.float32).to(DEVICE) if use_sinks else None

    out_s_full = swa_forward(q_s, k_s, v_s, window_size=W_s, sinks=sk_s, slab_pages=slab_pages)
    cache_s = SWARingKVCache(2, 2, W_s, 16, dtype=torch.bfloat16, device=DEVICE)
    dec_s = [
        cache_s.forward_chunk(
            q_s[:, :, t : t + 1, :],
            k_s[:, :, t : t + 1, :],
            v_s[:, :, t : t + 1, :],
            sinks=sk_s,
            slab_pages=slab_pages,
        )
        for t in range(S_s)
    ]
    out_s_dec = torch.cat(dec_s, dim=2)
    assert _u16_flips(out_s_dec, out_s_full) == 0, "From-scratch 1-token ring decode != full prefill"


@pytest.mark.parametrize(
    ("seq_len", "chunk_size", "window_size", "use_sinks"),
    [
        (512, 128, 128, False),   # Standard C == W, 4 chunks, 6 layers (causal cone 6*128 > 512)
        (384, 64, 128, True),     # Harder C < W (halo spans >1 chunk!) + attention sinks
        (300, 128, 128, True),    # Non-divisible tail chunk + sinks
    ],
)
def test_twosweep_exact_forward_and_untruncated_bptt_gradients_fp64(
    seq_len: int, chunk_size: int, window_size: int, use_sinks: bool
) -> None:
    """
    Verify in FP64 that `TwoSweepChunkedSWATrainer` matches monolithic full-sequence autograd
    to machine precision (~1e-13) on forward logits, input gradients `dX`, and ALL parameter
    gradients across L=6 layers (where the causal cone L*(W-1)+1 > seq_len), with 0 replayed
    halo tokens and 0 extra wire bytes.
    """
    torch.manual_seed(20261218 + seq_len + chunk_size)
    B, L, D, H_q, H_kv, V = 1, 6, 32, 4, 2, 16
    model = SWAStackModel(
        num_layers=L,
        hidden_size=D,
        num_heads=H_q,
        num_kv_heads=H_kv,
        window_size=window_size,
        vocab_size=V,
        intermediate_size=48,
        use_sinks=use_sinks,
        dtype=torch.float64,
        device="cpu",
    )
    x_base = torch.randn((B, seq_len, D), dtype=torch.float64)
    targets = torch.randint(0, V, (B, seq_len), dtype=torch.long)

    # Monolithic full-sequence forward + backward
    x_mono = x_base.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logits_mono = model(x_mono)
    loss_mono = F.cross_entropy(logits_mono.reshape(-1, V), targets.reshape(-1), reduction="sum") / (B * seq_len)
    loss_mono.backward()
    dx_mono = x_mono.grad.detach().clone()
    param_grads_mono = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    # Two-Sweep Chunked SWA Training (0 replay tokens, 0 extra wire bytes)
    x_two = x_base.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    trainer = TwoSweepChunkedSWATrainer(model, chunk_size=chunk_size, offload_boundaries_to_cpu=False)

    def chunk_loss_fn(logits_c: torch.Tensor, _c: int, t0: int, t1: int) -> torch.Tensor:
        return F.cross_entropy(
            logits_c.reshape(-1, V), targets[:, t0:t1].reshape(-1), reduction="sum"
        ) / (B * seq_len)

    logits_two, stats = trainer.forward_and_backward(x_two, chunk_loss_fn, return_logits=True)
    assert logits_two is not None
    assert stats.replayed_halo_tokens == 0
    assert stats.sampler_to_trainer_extra_wire_bytes == 0

    assert (logits_two - logits_mono).abs().max().item() < 1e-12
    assert abs(stats.loss_value - float(loss_mono.item())) < 1e-12
    assert x_two.grad is not None
    assert (x_two.grad - dx_mono).abs().max().item() < 1e-12
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        diff = (p.grad - param_grads_mono[name]).abs().max().item()
        assert diff < 1e-11, f"Untruncated BPTT mismatch on {name}: max_diff={diff}"


def test_twosweep_bf16_zero_bit_forward_and_naive_bounded_replay_diverges() -> None:
    """
    Verify BF16 `TwoSweepChunkedSWATrainer` under `set_batch_invariant_mode(True)` achieves
    exact 0-bit-flip forward logprobs (`KL = 0.0` bitwise) vs monolithic full-sequence rollout,
    and prove that naive `R = W` bounded token replay diverges (`KL > 0`) on multi-layer SWA.
    """
    torch.manual_seed(20261219)
    B, L, S, C, W, D, H_q, H_kv, V = 1, 6, 384, 128, 128, 64, 4, 2, 32
    model = SWAStackModel(
        num_layers=L,
        hidden_size=D,
        num_heads=H_q,
        num_kv_heads=H_kv,
        window_size=W,
        vocab_size=V,
        intermediate_size=None,
        use_sinks=True,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    x = torch.randn((B, S, D), dtype=torch.bfloat16, device=DEVICE)
    targets = torch.randint(0, V, (B, S), dtype=torch.long, device=DEVICE)

    def chunk_loss_fn(logits_c: torch.Tensor, _c: int, t0: int, t1: int) -> torch.Tensor:
        return F.cross_entropy(
            logits_c.float().reshape(-1, V), targets[:, t0:t1].reshape(-1), reduction="sum"
        ) / (B * S)

    with set_batch_invariant_mode(True):
        with torch.no_grad():
            logits_mono = model(x)
            lp_mono = F.log_softmax(logits_mono.float(), dim=-1)

        trainer = TwoSweepChunkedSWATrainer(model, chunk_size=C, offload_boundaries_to_cpu=True)
        for _step in range(2):
            model.zero_grad(set_to_none=True)
            x_two = x.clone().requires_grad_(True)
            logits_two, stats = trainer.forward_and_backward(x_two, chunk_loss_fn, return_logits=True)
            assert logits_two is not None
            assert stats.replayed_halo_tokens == 0
            assert _u16_flips(logits_two, logits_mono) == 0, "BF16 Two-Sweep forward must have 0 bit flips vs monolithic!"
            assert x_two.grad is not None and torch.isfinite(x_two.grad).all() and x_two.grad.abs().max().item() > 0.0

        lp_two = F.log_softmax(logits_two.float(), dim=-1)
        kl_two = (lp_mono.exp() * (lp_mono - lp_two)).sum(dim=-1).mean().item()
        assert kl_two == 0.0, f"Expected bitwise KL == 0.0, got {kl_two}"

        # Asymmetric Sweep 2 (primal-invariant Sweep 1 + unconstrained Sweep 2) must keep 0 fwd flips & valid grads
        trainer_asym = TwoSweepChunkedSWATrainer(
            model, chunk_size=C, offload_boundaries_to_cpu=True, asymmetric_sweep2=True
        )
        model.zero_grad(set_to_none=True)
        x_asym = x.clone().requires_grad_(True)
        logits_asym, stats_asym = trainer_asym.forward_and_backward(x_asym, chunk_loss_fn, return_logits=True)
        assert logits_asym is not None
        assert stats_asym.replayed_halo_tokens == 0
        assert _u16_flips(logits_asym, logits_mono) == 0, "Asymmetric Sweep 2 must preserve 0 forward bit flips!"
        assert x_asym.grad is not None and torch.isfinite(x_asym.grad).all() and x_asym.grad.abs().max().item() > 0.0
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Invalid grad on {name} under asymmetric_sweep2"
            assert p.grad.abs().max().item() > 0.0, f"Zero grad on {name} under asymmetric_sweep2"

        # Contrast: naive bounded replay (R = W prefix tokens per chunk, truncated at layer 0)
        # corrupts layers 1..L-1 and yields strictly positive KL divergence vs full sequence!
        naive_chunks = []
        with torch.no_grad():
            for c in range(S // C):
                t0 = c * C
                t1 = t0 + C
                r0 = max(0, t0 - W)
                out_sub = model(x[:, r0:t1, :])
                naive_chunks.append(out_sub[:, t0 - r0 :, :])
        logits_naive = torch.cat(naive_chunks, dim=1)
        lp_naive = F.log_softmax(logits_naive.float(), dim=-1)
        kl_naive = (lp_mono.exp() * (lp_mono - lp_naive)).sum(dim=-1).mean().item()
        assert _u16_flips(logits_naive, logits_mono) > 0
        assert kl_naive > 1e-5, f"Expected naive R=W replay to corrupt multi-layer SWA (KL > 0), got {kl_naive}"


def test_swa_window_size_vs_window_size_left_conventions_and_guards() -> None:
    """
    Verify explicit `window_size=W` (HuggingFace total tokens) vs. `window_size_left=W-1`
    (FlashAttention / vLLM preceding tokens) 0-ULP equivalence and unambiguous error guards.
    """
    gen = torch.Generator(device="cpu").manual_seed(20261221)
    B, H_q, H_kv, S, D = 2, 4, 2, 160, 16
    W = 64
    q = torch.randn((B, H_q, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    k = torch.randn((B, H_kv, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    v = torch.randn((B, H_kv, S, D), generator=gen).to(torch.bfloat16).to(DEVICE)
    sinks = torch.randn((H_q,), generator=gen, dtype=torch.float32).to(DEVICE)

    assert swa_ring_num_pages(W) == swa_ring_num_pages(window_size_left=W - 1)
    out_total = swa_forward(q, k, v, window_size=W, sinks=sinks)
    out_left = swa_forward(q, k, v, window_size_left=W - 1, sinks=sinks)
    assert _u16_flips(out_total, out_left) == 0

    # Verify off-by-one (513 vs 512 analogue: W+1 vs W) actually changes output bits
    out_off_by_one = swa_forward(q, k, v, window_size_left=W, sinks=sinks)
    assert _u16_flips(out_total, out_off_by_one) > 0

    ring_total = SWARingKVCache(B, H_kv, window_size=W, head_dim=D, dtype=torch.bfloat16, device=DEVICE)
    ring_left = SWARingKVCache(B, H_kv, head_dim=D, window_size_left=W - 1, dtype=torch.bfloat16, device=DEVICE)
    assert ring_total.window_size == ring_left.window_size == W
    assert _u16_flips(ring_total.forward_chunk(q, k, v, sinks=sinks), ring_left.forward_chunk(q, k, v, sinks=sinks)) == 0

    m_left = SWAStackModel(2, 32, 4, 2, window_size_left=W - 1, vocab_size=16, dtype=torch.bfloat16, device=DEVICE)
    assert m_left.window_size == W and all(layer.window_size == W for layer in m_left.layers)

    # Ambiguous tuples, missing both, passing both, booleans, and out-of-range values must raise cleanly
    with pytest.raises(TypeError, match="window_size_left"):
        swa_forward(q, k, v, window_size=(W - 1, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not both"):
        swa_forward(q, k, v, window_size=W, window_size_left=W - 1)
    with pytest.raises(ValueError, match="Must specify"):
        swa_forward(q, k, v)
    with pytest.raises(ValueError, match=">= 0"):
        swa_forward(q, k, v, window_size_left=-1)
    with pytest.raises(TypeError):
        swa_forward(q, k, v, window_size=True)  # type: ignore[arg-type]
