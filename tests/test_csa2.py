"""
Behavioral E2E tests for Deterministic CSA2 (DeepSeek-V4.1-Flash, arXiv:2609.19969).

Verifies observable end-to-end contracts through the public `fleet_invariant_ops.csa2` API:
  1. Exact 40-layer V4.1-Flash topology, 890 B/tok global KV byte budget, and 0 tape bytes on
     all 30 Reuse + 2 Pure-SWA layers, plus IEEE bit-level FP4/MXFP4/FP8 RNE & Proposition 1.
  2. Canonical lexicographic `(score, -pos_idx)` tie-broken Top-K & HSI candidate pool invariance
     under engineered exact ties, signed zeros, batch size changes, and growing KV caches.
  3. Disjoint Global Top-K + Local SWA-W + Attention Sink combined readout against an independent
     FP64 oracle (zero double-counting at `2*m + 1 < t - W + 1` / `j < t - W + 1`).
  4. Bitwise 0-flip (`KL == 0.0`) parity between CED prefill + 1-token autoregressive decode
     (`B=1` vs `B=4`, odd & even prompt lengths) and single-pass `forward_rl_rollout`
     (`asymmetric_checkpoint`), contrasted against nonzero flips when `ignore_ced_replay_cut=True`
     or `scale_scope="per_batch"`.
  5. `asymmetric_checkpoint` backward gradient cosine `> 0.999` vs an independent FP64 reference
     across Encoder, CED boundary, Indexer Q/K/W, Main Q/KV, SWA, attention sinks, and LM head.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import fleet_invariant_ops as fio
from fleet_invariant_ops.csa2 import (
    CSA2Config,
    DeterministicCSA2Model,
    apply_canonical_rope,
    build_hsi_candidate_pool,
    canonical_topk_indices,
    csa2_combined_attention,
    dequantize_fp4_e2m1_e4m3,
    dequantize_fp8_e4m3,
    dequantize_mxfp4_e2m1_ue8m0,
    quantize_fp4_e2m1_e4m3,
    quantize_fp8_e4m3,
    quantize_mxfp4_e2m1_ue8m0,
    verify_v41_flash_kv_byte_budget,
)
from tests._helpers import bit_equal as _bit_equal
from tests._helpers import bit_flips as _bit_flips
from tests._helpers import cosine_sim as _cosine
from tests._helpers import get_test_device as _device


def _fp64_csa2_combined_attention_oracle(
    q_t: torch.Tensor,
    c_swa_t: torch.Tensor,
    sinks_t: torch.Tensor,
    pos_t: torch.Tensor,
    *,
    window_size: int,
    swa_min_pos: int = 0,
    swa_base_pos: int = 0,
    c_glb_t: torch.Tensor | None = None,
    g_idx: torch.Tensor | None = None,
    g_val: torch.Tensor | None = None,
    g_scr: torch.Tensor | None = None,
    idx_bias_scale: float = 0.125,
    assert_disjoint: bool = False,
) -> torch.Tensor:
    """Independent FP64 mathematical oracle for disjoint Global Top-K + Local SWA + Sink attention."""
    B, Sq, H, D_c = q_t.shape
    dev = q_t.device
    sm_s = D_c**-0.5
    outs = []
    for sq in range(Sq):
        tp = int(pos_t[sq].item())
        w0 = max(swa_min_pos, tp - window_size + 1)
        swa_slice = c_swa_t[:, w0 - swa_base_pos : tp - swa_base_pos + 1]
        if c_glb_t is not None and g_idx is not None and g_val is not None and g_idx.shape[-1] > 0:
            if assert_disjoint:
                swa_set = set(range(w0, tp + 1))
                for b in range(B):
                    g_set = {
                        int(g_idx[b, sq, j].item())
                        for j in range(g_idx.shape[-1])
                        if bool(g_val[b, sq, j].item())
                    }
                    assert g_set.isdisjoint(swa_set)
            b_i = torch.arange(B, device=dev)[:, None]
            cg_sel = c_glb_t[b_i, g_idx[:, sq]]
            kv_all = torch.cat((cg_sel, swa_slice), dim=1)
            val_all = torch.cat(
                (g_val[:, sq], torch.ones((B, swa_slice.shape[1]), dtype=torch.bool, device=dev)), dim=1
            )
            logits = torch.einsum("bhd,bkd->bhk", q_t[:, sq], kv_all) * sm_s
            if g_scr is not None:
                logits = logits + F.pad(g_scr[:, sq].unsqueeze(1) * idx_bias_scale, (0, swa_slice.shape[1]))
        else:
            kv_all = swa_slice
            val_all = torch.ones((B, swa_slice.shape[1]), dtype=torch.bool, device=dev)
            logits = torch.einsum("bhd,bkd->bhk", q_t[:, sq], kv_all) * sm_s
        logits = logits.masked_fill(~val_all.unsqueeze(1), float("-inf"))
        sk_col = sinks_t.view(1, H, 1).expand(B, H, 1)
        probs = F.softmax(torch.cat((logits, sk_col), dim=-1), dim=-1)[..., : kv_all.shape[1]]
        outs.append(torch.einsum("bhk,bkd->bhd", probs, kv_all))
    return torch.stack(outs, dim=1)


# ==============================================================================
# 1. Exact 40-Layer Topology, 890 B/tok Byte Budget, & FP4/MXFP4/FP8 Bit-Level RNE
# ==============================================================================


def test_v41_flash_40layer_topology_890b_budget_and_zero_reuse_tape() -> None:
    """Verify exact 40-layer V4.1-Flash topology, 890 B/tok global KV budget, and 0 tape on 32/40 layers."""
    full_cfg = CSA2Config.v41_flash_full()
    budget = verify_v41_flash_kv_byte_budget(full_cfg)

    assert budget["num_layers"] == 40
    assert budget["num_encoder_layers"] == 20
    assert budget["num_decoder_layers"] == 20
    assert budget["pure_swa_layers"] == [0, 1]
    assert budget["kv_source_layers"] == [2, 8, 14, 20]
    assert budget["index_source_layers"] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert len(budget["reuse_layers"]) == 30
    assert budget["zero_tape_layer_count"] == 32

    assert budget["main_kv_payload_bytes"] == 256
    assert budget["main_kv_scale_bytes"] == 32
    assert budget["main_kv_entry_bytes"] == 288
    assert budget["idx_k_payload_bytes"] == 64
    assert budget["idx_k_scale_bytes"] == 4
    assert budget["idx_k_entry_bytes"] == 68
    assert budget["combined_entry_bytes"] == 356
    assert budget["encoder_global_bytes_per_token"] == 534.0
    assert budget["decoder_global_bytes_per_token"] == 356.0
    assert budget["total_global_bytes_per_token"] == 890.0
    assert budget["tape_amortized_bytes_per_token_layer"] == pytest.approx(204.8, abs=1e-9)

    # Verify live 40-layer runtime KV storage and tape recording on a scaled 40-layer model
    dev = _device()
    cfg40 = CSA2Config.v41_flash_40l_scaled(
        vocab_size=64,
        d_model=32,
        num_heads=4,
        d_nope=24,
        d_rope=8,
        d_idx=32,
        num_idx_heads=2,
        ffn_dim=32,
        window_size=8,
        top_k=4,
        hsi_block_size=8,
        hsi_top_blocks=4,
        max_seq_len=128,
    )
    model40 = DeterministicCSA2Model(cfg40, dtype=torch.bfloat16, device=dev, seed=4041)
    b40 = verify_v41_flash_kv_byte_budget(cfg40)
    gen = torch.Generator(device="cpu").manual_seed(4042)
    full_ids = torch.randint(0, cfg40.vocab_size, (1, 32), generator=gen).to(dev)

    # Serving cache global bytes must match exact formula (3 * (entry_b / 2) + 1 * entry_b) * S
    _, cache = model40.ced_prefill(full_ids, keep_tokens=8)
    assert cache.global_kv_bytes_used() == int(b40["total_global_bytes_per_token"] * 32)
    assert sorted(cache.global_kv_packed.keys()) == [2, 8, 14, 20]

    # RL learner forward records Top-K tape ONLY on the 8 index-source layers (0 B on 30 Reuse + 2 SWA)
    _, _, tape = model40.forward_rl_rollout(full_ids, prompt_len=24, keep_tokens=8, use_asymmetric_ckpt=True)
    summary = tape.summary()
    assert summary["num_entries"] == 9  # 8 index-source layers + 1 scalar ced_replay_cut
    for l_idx in cfg40.index_source_layers:
        assert tape.has_key(f"L{l_idx}_csa2_topk_idx")
    for l_idx in (*cfg40.reuse_layers, *cfg40.pure_swa_layers):
        assert not tape.has_key(f"L{l_idx}_csa2_topk_idx")


def test_quantization_rne_midpoints_idempotence_and_proposition1_scope() -> None:
    """Verify IEEE E2M1/E4M3/UE8M0 RNE midpoints, idempotence, and Proposition 1 batch invariance."""
    dev = _device()

    # Exact E2M1 dyadic midpoints with scale=1.0 (anchor max=6.0 in slot 0 so scale is exactly 1.0)
    midpoints = torch.tensor(
        [[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0]],
        dtype=torch.float32,
        device=dev,
    )
    expected_rne = torch.tensor(
        [[6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0, -6.0]],
        dtype=torch.float32,
        device=dev,
    )
    packed_m, scales_m = quantize_fp4_e2m1_e4m3(midpoints, group_size=16, scale_scope="per_token")
    deq_m = dequantize_fp4_e2m1_e4m3(packed_m, scales_m, group_size=16, out_dtype=torch.float32)
    assert torch.equal(deq_m, expected_rne), f"E2M1 RNE mismatch: got {deq_m} vs {expected_rne}"

    # Re-quantizing dequantized values must be 100% bit-idempotent across FP4, MXFP4, and FP8
    gen = torch.Generator(device="cpu").manual_seed(1337)
    x = (torch.randn(4, 16, 128, generator=gen) * 1.7).to(torch.bfloat16).to(dev)
    x[1] *= 7.5  # Deliberately different dynamic range across batch rows to test Proposition 1

    for q_fn, dq_fn, gsz in (
        (quantize_fp4_e2m1_e4m3, dequantize_fp4_e2m1_e4m3, 16),
        (quantize_mxfp4_e2m1_ue8m0, dequantize_mxfp4_e2m1_ue8m0, 32),
        (quantize_fp8_e4m3, dequantize_fp8_e4m3, 16),
    ):
        p_b4, s_b4 = q_fn(x, group_size=gsz, scale_scope="per_token")
        p_b1, s_b1 = q_fn(x[:1], group_size=gsz, scale_scope="per_token")
        assert torch.equal(p_b4[:1], p_b1) and torch.equal(s_b4[:1], s_b1), "per_token violated batch invariance!"

        dq_b4 = dq_fn(p_b4, s_b4, group_size=gsz, out_dtype=torch.bfloat16)
        dq_b1 = dq_fn(p_b1, s_b1, group_size=gsz, out_dtype=torch.bfloat16)
        assert _bit_equal(dq_b4[:1], dq_b1)

        # Idempotence on FP32 exact dequantized values
        dq_f32 = dq_fn(p_b1, s_b1, group_size=gsz, out_dtype=torch.float32)
        p_re, s_re = q_fn(dq_f32, group_size=gsz, scale_scope="per_token")
        dq_re = dq_fn(p_re, s_re, group_size=gsz, out_dtype=torch.float32)
        assert _bit_equal(dq_f32, dq_re), "Quant -> dequant -> quant was not idempotent!"

        # Proposition 1 violation control (`scale_scope="per_batch"`) MUST drift between B=1 and B=4
        pb_b4, sb_b4 = q_fn(x, group_size=gsz, scale_scope="per_batch")
        pb_b1, sb_b1 = q_fn(x[:1], group_size=gsz, scale_scope="per_batch")
        dqb_b4 = dq_fn(pb_b4, sb_b4, group_size=gsz, out_dtype=torch.bfloat16)
        dqb_b1 = dq_fn(pb_b1, sb_b1, group_size=gsz, out_dtype=torch.bfloat16)
        assert _bit_flips(dqb_b4[:1], dqb_b1) > 0, "per_batch control unexpectedly showed 0 drift!"


# ==============================================================================
# 2. Canonical Lexicographic Tie-Broken Top-K & HSI Candidate Pool Invariance
# ==============================================================================


def test_canonical_topk_and_hsi_exact_tie_invariance() -> None:
    """Engineered exact FP4/MXFP4 score ties and signed zeros resolve identically across B=1, B=4, and N_kv."""
    dev = _device()

    # Exact ties across +0.0, -0.0, positive, and negative quantized values
    row0 = torch.tensor(
        [-1.0, 0.0, -0.0, 1.5, 1.5, 1.5, 2.0, 1.5, -1.0, 0.0, 2.0, 1.5],
        dtype=torch.float32,
        device=dev,
    )
    # Scores at indices: 2.0 at {6, 10}; 1.5 at {3, 4, 5, 7, 11}; 0.0/-0.0 at {1, 2, 9}; -1.0 at {0, 8}
    # For k=5, lexicographic (score, -pos_idx) MUST choose {6, 10} (2.0) and {3, 4, 5} (smallest 3 of 1.5),
    # returned in strictly ascending order: [3, 4, 5, 6, 10]!
    scores_b4 = torch.stack(
        [row0, torch.full_like(row0, 0.5), torch.linspace(-2.0, 2.0, 12, device=dev), -row0],
        dim=0,
    ).unsqueeze(1)  # [4, 1, 12]
    valid_b4 = torch.ones_like(scores_b4, dtype=torch.bool)
    valid_b4[:, :, 11] = False

    idx_b4, val_b4 = canonical_topk_indices(scores_b4, k=5, valid_mask=valid_b4)
    idx_b1, val_b1 = canonical_topk_indices(scores_b4[:1], k=5, valid_mask=valid_b4[:1])

    assert torch.equal(idx_b4[:1], idx_b1) and torch.equal(val_b4[:1], val_b1)
    assert idx_b1[0, 0].tolist() == [3, 4, 5, 6, 10]
    assert val_b1[0, 0].all()

    # Signed-zero tie check: +0.0 at idx 1 and -0.0 at idx 2 must tie strictly on -pos_idx (idx 1 beats idx 2)
    z_scores = torch.tensor([[[-0.0, 0.0, -0.0, 0.0]]], dtype=torch.float32, device=dev)
    z_idx, z_val = canonical_topk_indices(z_scores, k=2)
    assert z_idx[0, 0].tolist() == [0, 1] and z_val[0, 0].all()

    # Fewer valid items than k: valid indices sorted ascending FIRST, invalid fillers at the tail
    sparse_valid = torch.zeros((1, 1, 12), dtype=torch.bool, device=dev)
    sparse_valid[0, 0, [2, 7, 9]] = True
    s_idx, s_val = canonical_topk_indices(scores_b4[:1], k=5, valid_mask=sparse_valid)
    assert s_val[0, 0].tolist() == [True, True, True, False, False]
    assert s_idx[0, 0, :3].tolist() == [2, 7, 9]

    # HSI candidate pool: non-multiple-of-8 length (N_kv=37), exact tied blocks, latest block forced to survive
    N_kv = 37
    hsi_scores = torch.full((4, 2, N_kv), 1.0, dtype=torch.float32, device=dev)
    # Give latest visible block (q_pos=36 -> block 4: positions 32..36) a terrible score -1000.0 -> must still survive!
    hsi_scores[:, :, 32:] = -1000.0
    # Blocks 0, 1, 2, 3 all tie at amax=1.0; with top_blocks=3, block 4 (forced +inf) + blocks 0, 1 (lexicographic tie-break) win!
    q_pos = torch.tensor([25, 36], dtype=torch.int64, device=dev)
    pool_b4, pval_b4 = build_hsi_candidate_pool(hsi_scores, q_pos, block_size=8, top_blocks=3)
    pool_b1, pval_b1 = build_hsi_candidate_pool(hsi_scores[:1], q_pos, block_size=8, top_blocks=3)

    assert torch.equal(pool_b4[:1], pool_b1) and torch.equal(pval_b4[:1], pval_b1)
    valid_q1 = pool_b1[0, 1][pval_b1[0, 1]].tolist()
    assert valid_q1 == list(range(16)) + list(range(32, 37))

    # Decode-vs-prefill invariance for q_pos=25: N_kv=26 (decode) vs N_kv=37 (prefill) must yield identical valid positions
    pool_dec, pval_dec = build_hsi_candidate_pool(hsi_scores[:1, :1, :26], q_pos[:1], block_size=8, top_blocks=3)
    assert pool_dec[0, 0][pval_dec[0, 0]].tolist() == pool_b1[0, 0][pval_b1[0, 0]].tolist()


# ==============================================================================
# 3. Combined Disjoint Global + SWA + Sink Readout Oracle Verification
# ==============================================================================


def test_combined_disjoint_global_swa_sink_matches_fp64_oracle_and_decode() -> None:
    """Verify combined attention against independent FP64 oracle and 0-bit decode==prefill parity."""
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(9991)
    B, S, H, D_c, W, K = 2, 40, 4, 64, 12, 6

    q = (torch.randn(B, S, H, D_c, generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    c_swa = (torch.randn(B, S, D_c, generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    c_glb = (torch.randn(B, S, D_c, generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    sinks = torch.linspace(-0.8, 0.2, H, dtype=torch.float32, device=dev)
    raw_scores = torch.randn(B, S, S, generator=gen, dtype=torch.float32).to(dev)

    q_pos = torch.arange(S, device=dev, dtype=torch.int64)
    k_pos = torch.arange(S, device=dev, dtype=torch.int64)
    # Disjoint Decoder boundary: j < t - W + 1
    disjoint_valid = (k_pos[None, :] < (q_pos[:, None] - W + 1))[None, :, :].expand(B, S, S)
    g_idx, g_val = canonical_topk_indices(raw_scores, K, disjoint_valid)
    g_scr = torch.where(g_val, torch.gather(raw_scores, -1, g_idx), torch.zeros_like(g_idx, dtype=torch.float32))

    # Canonical full prefill vs 1-token decode loop (strict 0-bit parity!)
    out_pref = csa2_combined_attention(
        q, c_swa, sinks, q_pos, window_size=W, swa_min_pos=0, swa_base_pos=0,
        c_global=c_glb, global_idx=g_idx, global_valid=g_val, sel_idx_scores=g_scr,
        idx_bias_scale=0.125, canonical=True,
    )
    dec_steps = []
    for t in range(S):
        win_base = max(0, t - W + 1)
        out_t = csa2_combined_attention(
            q[:1, t : t + 1],
            c_swa[:1, win_base : t + 1],
            sinks,
            q_pos[t : t + 1],
            window_size=W,
            swa_min_pos=0,
            swa_base_pos=win_base,
            c_global=c_glb[:1, : t + 1],
            global_idx=g_idx[:1, t : t + 1],
            global_valid=g_val[:1, t : t + 1],
            sel_idx_scores=g_scr[:1, t : t + 1],
            idx_bias_scale=0.125,
            canonical=True,
        )
        dec_steps.append(out_t)
    out_dec = torch.cat(dec_steps, dim=1)
    assert _bit_equal(out_pref[:1], out_dec), "Combined CSA2 attention drifted between prefill and 1-tok decode!"

    # Independent FP64 mathematical oracle (explicit disjoint union {global} U {swa} U {sink})
    oracle = _fp64_csa2_combined_attention_oracle(
        q.double(),
        c_swa.double(),
        sinks.double(),
        q_pos,
        window_size=W,
        c_glb_t=c_glb.double(),
        g_idx=g_idx,
        g_val=g_val,
        g_scr=g_scr.double(),
        idx_bias_scale=0.125,
        assert_disjoint=True,
    )

    assert _cosine(out_pref, oracle) > 0.99999
    assert float((out_pref.double() - oracle).abs().max().item()) < 2e-2


@pytest.mark.parametrize("canonical", [True, False])
def test_combined_attention_gradients_match_fp64_oracle(canonical: bool) -> None:
    """
    Verify `csa2_combined_attention` backward gradients (`dQ`, `dC_swa`, `dC_glb`, `d_sel_idx_scores`,
    `dSinks`) against an independent FP64 oracle across both `canonical=True` and `canonical=False`
    with CED `swa_min_pos > 0` and partial valid global masks.
    """
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(9993)
    B, S_total, t_cut, H, D_c, W, K = 2, 36, 12, 8, 64, 10, 6
    S_q = S_total - t_cut

    q_base = (torch.randn(B, S_q, H, D_c, generator=gen) * 0.4).to(dev)
    c_swa_base = (torch.randn(B, S_q, D_c, generator=gen) * 0.4).to(dev)
    c_glb_base = (torch.randn(B, S_total, D_c, generator=gen) * 0.4).to(dev)
    sinks_base = torch.linspace(-0.7, 0.3, H, dtype=torch.float32, device=dev)
    raw_scores = torch.randn(B, S_q, S_total, generator=gen, dtype=torch.float32).to(dev)
    grad_out = (torch.randn(B, S_q, H, D_c, generator=gen) * 0.3).to(dev)

    q_pos = torch.arange(t_cut, S_total, device=dev, dtype=torch.int64)
    k_pos = torch.arange(S_total, device=dev, dtype=torch.int64)
    disjoint_valid = (k_pos[None, :] < (q_pos[:, None] - W + 1))[None, :, :].expand(B, S_q, S_total)
    g_idx, g_val = canonical_topk_indices(raw_scores, K, disjoint_valid)
    g_scr_base = torch.where(g_val, torch.gather(raw_scores, -1, g_idx), torch.zeros_like(g_idx, dtype=torch.float32))

    # Independent FP64 oracle forward + autograd
    q64 = q_base.double().requires_grad_(True)
    cs64 = c_swa_base.double().requires_grad_(True)
    cg64 = c_glb_base.double().requires_grad_(True)
    sk64 = sinks_base.double().requires_grad_(True)
    sc64 = g_scr_base.double().requires_grad_(True)
    y64 = _fp64_csa2_combined_attention_oracle(
        q64,
        cs64,
        sk64,
        q_pos,
        window_size=W,
        swa_min_pos=t_cut,
        swa_base_pos=t_cut,
        c_glb_t=cg64,
        g_idx=g_idx,
        g_val=g_val,
        g_scr=sc64,
        idx_bias_scale=0.125,
    )
    g_ref = torch.autograd.grad((y64 * grad_out.double()).sum(), (q64, cs64, cg64, sc64, sk64))

    for dtype, min_cos in ((torch.float32, 0.99999), (torch.bfloat16, 0.999)):
        q_t = q_base.to(dtype).detach().requires_grad_(True)
        cs_t = c_swa_base.to(dtype).detach().requires_grad_(True)
        cg_t = c_glb_base.to(dtype).detach().requires_grad_(True)
        sk_t = sinks_base.detach().clone().requires_grad_(True)
        sc_t = g_scr_base.detach().clone().requires_grad_(True)

        y_t = csa2_combined_attention(
            q_t, cs_t, sk_t, q_pos,
            window_size=W, swa_min_pos=t_cut, swa_base_pos=t_cut,
            c_global=cg_t, global_idx=g_idx, global_valid=g_val, sel_idx_scores=sc_t,
            idx_bias_scale=0.125, canonical=canonical,
        )
        grads = torch.autograd.grad((y_t.float() * grad_out.float()).sum(), (q_t, cs_t, cg_t, sc_t, sk_t))
        for name, g_got, g_exp in zip(("dQ", "dC_swa", "dC_glb", "d_scr", "dSinks"), grads, g_ref, strict=True):
            assert torch.isfinite(g_got).all(), f"Non-finite {name} for canonical={canonical}, dtype={dtype}"
            cos = _cosine(g_got, g_exp)
            assert cos > min_cos, f"Low {name} cosine for canonical={canonical}, dtype={dtype}: {cos:.6f}"


def test_combined_attention_sharp_bos_sink_gradients_immune_to_cancellation_floor() -> None:
    """
    Adversarial sharp / saturated attention stress test (logit gap ~18 on BOS key + strong
    learned sink logit +14): verify Shared-KV MQA (`k = v = c`) has zero non-cancellation
    gradient floor (`cos > 0.999` vs FP64 oracle on all 5 gradients, even in BF16).
    """
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(20260921)
    B, S, H, D_c, W, K = 1, 32, 8, 64, 8, 8

    q_base = (torch.randn(B, S, H, D_c, generator=gen) * 0.4).to(dev)
    c_swa_base = (torch.randn(B, S, D_c, generator=gen) * 0.4).to(dev)
    c_glb_base = (torch.randn(B, S, D_c, generator=gen) * 0.4).to(dev)
    # Create a sharp BOS sink at global position 0 aligned with Q -> logit gap ~18 (`p_0 -> 1 - 1e-8`)
    bos_dir = torch.randn(D_c, generator=gen).to(dev)
    bos_dir = bos_dir / bos_dir.norm()
    c_glb_base[:, 0, :] = bos_dir * 6.0
    q_base[:, :, 0:4, :] = q_base[:, :, 0:4, :] + bos_dir * 24.0  # heads 0..3 strongly attend BOS
    sinks_base = torch.tensor([-0.5, -0.5, -0.5, -0.5, 14.0, 14.0, 0.0, -1.0], dtype=torch.float32, device=dev)

    q_pos = torch.arange(S, device=dev, dtype=torch.int64)
    k_pos = torch.arange(S, device=dev, dtype=torch.int64)
    disjoint_valid = (k_pos[None, :] < (q_pos[:, None] - W + 1))[None, :, :].expand(B, S, S)
    raw_scores = torch.randn(B, S, S, generator=gen, dtype=torch.float32).to(dev)
    raw_scores[:, :, 0] = 10.0  # guarantee BOS position 0 is always selected in Top-K
    g_idx, g_val = canonical_topk_indices(raw_scores, K, disjoint_valid)
    g_scr_base = torch.where(g_val, torch.gather(raw_scores, -1, g_idx), torch.zeros_like(g_idx, dtype=torch.float32))
    grad_out = (torch.randn(B, S, H, D_c, generator=gen) * 0.3).to(dev)

    q64 = q_base.double().requires_grad_(True)
    cs64 = c_swa_base.double().requires_grad_(True)
    cg64 = c_glb_base.double().requires_grad_(True)
    sk64 = sinks_base.double().requires_grad_(True)
    sc64 = g_scr_base.double().requires_grad_(True)
    y64 = _fp64_csa2_combined_attention_oracle(
        q64,
        cs64,
        sk64,
        q_pos,
        window_size=W,
        c_glb_t=cg64,
        g_idx=g_idx,
        g_val=g_val,
        g_scr=sc64,
        idx_bias_scale=0.125,
    )
    g_ref = torch.autograd.grad((y64 * grad_out.double()).sum(), (q64, cs64, cg64, sc64, sk64))

    for canonical in (True, False):
        q_t = q_base.to(torch.bfloat16).detach().requires_grad_(True)
        cs_t = c_swa_base.to(torch.bfloat16).detach().requires_grad_(True)
        cg_t = c_glb_base.to(torch.bfloat16).detach().requires_grad_(True)
        sk_t = sinks_base.detach().clone().requires_grad_(True)
        sc_t = g_scr_base.detach().clone().requires_grad_(True)
        y_t = csa2_combined_attention(
            q_t, cs_t, sk_t, q_pos,
            window_size=W, swa_min_pos=0, swa_base_pos=0,
            c_global=cg_t, global_idx=g_idx, global_valid=g_val, sel_idx_scores=sc_t,
            idx_bias_scale=0.125, canonical=canonical,
        )
        grads = torch.autograd.grad((y_t.float() * grad_out.float()).sum(), (q_t, cs_t, cg_t, sc_t, sk_t))
        for name, g_got, g_exp in zip(("dQ", "dC_swa", "dC_glb", "d_scr", "dSinks"), grads, g_ref, strict=True):
            assert torch.isfinite(g_got).all()
            cos = _cosine(g_got, g_exp)
            assert cos > 0.999, f"Sharp BOS-sink {name} collapsed for canonical={canonical}: {cos:.6f}"


# ==============================================================================
# 4. End-to-End CED Prefill + Decode vs Matched-Cut RL Learner (`KL == 0.0`)
# ==============================================================================


@pytest.mark.parametrize("prompt_len", [45, 48])  # Odd & even prompts exercise r=2 pending-pair logic
def test_ced_prefill_decode_vs_rl_learner_kl0_and_controls(prompt_len: int) -> None:
    """
    Bitwise 0-flip (`KL == 0.0`) rollout logprob parity across CED prefill + 1-token decode
    (`B=1` vs `B=4`) and single-pass `forward_rl_rollout` (`asymmetric_checkpoint`), contrasted
    against nonzero flips & `KL > 0` when `ignore_ced_replay_cut=True` or `scale_scope="per_batch"`.
    """
    dev = _device()
    cfg = CSA2Config.compact(window_size=12, top_k=6, hsi_block_size=4, hsi_top_blocks=4)
    model = DeterministicCSA2Model(cfg, dtype=torch.bfloat16, device=dev, seed=202612)

    B, G, keep_tokens = 4, 8, 12
    gen = torch.Generator(device="cpu").manual_seed(7000 + prompt_len)
    prompt_ids = torch.randint(0, cfg.vocab_size, (B, prompt_len), generator=gen).to(dev)
    gen_ids = torch.randint(0, cfg.vocab_size, (B, G), generator=gen).to(dev)
    full_ids = torch.cat((prompt_ids, gen_ids), dim=1)

    # 1. Serving path: CED prefill + 1-token autoregressive decode at B=1 and B=4
    lp_srv_b1, act_srv_b1, _ = model.generate_rollout_logprobs(prompt_ids[:1], gen_ids[:1], keep_tokens=keep_tokens)
    lp_srv_b4, act_srv_b4, _ = model.generate_rollout_logprobs(prompt_ids, gen_ids, keep_tokens=keep_tokens)
    assert _bit_equal(lp_srv_b1, lp_srv_b4[:1]), "Serving B=1 vs B=4 drifted!"
    assert _bit_equal(act_srv_b1, act_srv_b4[:1])

    # 2. Matched-cut single-pass RL learner (`asymmetric_checkpoint=True` & `False` with grads enabled!)
    lp_rl_b4, act_rl_b4, tape_rl = model.forward_rl_rollout(
        full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=True
    )
    lp_rl_b1, act_rl_b1, _ = model.forward_rl_rollout(
        full_ids[:1], prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=True
    )
    lp_rl_unckpt, _, _ = model.forward_rl_rollout(
        full_ids[:1], prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=False
    )
    assert _bit_flips(lp_srv_b1, lp_rl_b1) == 0, "CED decode vs matched-cut RL learner had bit flips!"
    assert _bit_flips(lp_srv_b1, lp_rl_unckpt) == 0, "Uncheckpointed grad-enabled RL forward drifted!"
    assert _bit_flips(act_srv_b1, act_rl_b1) == 0
    assert _bit_flips(lp_srv_b4, lp_rl_b4) == 0, "CED decode B=4 vs matched-cut RL learner B=4 had bit flips!"
    assert _bit_flips(act_srv_b1, act_rl_b4[:1]) == 0
    kl_matched = float((torch.exp(lp_srv_b4.double()) * (lp_srv_b4.double() - lp_rl_b4.double())).sum(dim=-1).mean().item())
    assert kl_matched == 0.0, f"Expected exact KL == 0.0, got {kl_matched}"

    # Verify tape only recorded index-source layers + ced_replay_cut (0 B on Reuse + Pure SWA)
    assert tape_rl.has_key("ced_replay_cut")
    for l_idx in (*cfg.reuse_layers, *cfg.pure_swa_layers):
        assert not tape_rl.has_key(f"L{l_idx}_csa2_topk_idx")

    # 3. Control A: Naive full-depth RL training (`ignore_ced_replay_cut=True`) MUST diverge (`KL > 0`)!
    lp_nocut, act_nocut, _ = model.forward_rl_rollout(
        full_ids[:1],
        prompt_len=prompt_len,
        keep_tokens=keep_tokens,
        use_asymmetric_ckpt=False,
        ignore_ced_replay_cut=True,
    )
    flips_nocut = _bit_flips(lp_srv_b1, lp_nocut)
    kl_nocut = float((torch.exp(lp_srv_b1.double()) * (lp_srv_b1.double() - lp_nocut.double())).sum(dim=-1).mean().item())
    assert flips_nocut > 0 and kl_nocut > 0.0, "Ignoring CED replay cut unexpectedly gave KL == 0!"
    assert float((act_srv_b1 - act_nocut).abs().max().item()) > 0.0

    # 4. Control B: Proposition 1 violation (`scale_scope="per_batch"`) MUST diverge between B=1 decode and B=4 RL!
    lp_pb_b1, _, _ = model.generate_rollout_logprobs(
        prompt_ids[:1], gen_ids[:1], keep_tokens=keep_tokens, scale_scope="per_batch"
    )
    lp_pb_b4, _, _ = model.forward_rl_rollout(
        full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=False, scale_scope="per_batch"
    )
    assert _bit_flips(lp_pb_b1, lp_pb_b4[:1]) > 0, "per_batch quantization control unexpectedly showed 0 flips!"


# ==============================================================================
# 5. Asymmetric Checkpoint Backward Gradient Fidelity vs Independent FP64 Reference
# ==============================================================================


def _fp64_reference_forward_rollout(
    model: DeterministicCSA2Model,
    full_ids: torch.Tensor,
    *,
    prompt_len: int,
    keep_tokens: int,
    tape: fio.DeterministicControlTape,
    quant_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Independent pure-FP64 differentiable reference for `DeterministicCSA2Model.forward_rl_rollout`.

    Replays the exact primal taped discrete Top-K selections from `tape` while executing every
    continuous matmul, RMSNorm, RoPE, SwiGLU, softmax, and STE quant/dequant in `float64` so
    gradient cosine directly measures Class IV `asymmetric_checkpoint` adjoint fidelity.
    """
    cfg = model.config
    B, S = full_ids.shape
    G = S - prompt_len
    dev = full_ids.device
    t_cut = max(0, prompt_len - keep_tokens)

    p64: dict[str, torch.Tensor] = {
        name: p.detach().double().requires_grad_(True) for name, p in model.named_parameters()
    }
    cos_m64, sin_m64 = model.cos_main.double(), model.sin_main.double()
    cos_i64, sin_i64 = model.cos_idx.double(), model.sin_idx.double()

    def rms64(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6) * w

    def rope64(x: torch.Tensor, pos: torch.Tensor, ctab: torch.Tensor, stab: torch.Tensor, d_rope: int) -> torch.Tensor:
        if d_rope == 0:
            return x
        c = ctab.index_select(0, pos)
        s = stab.index_select(0, pos)
        if x.ndim == 4:
            c, s = c[None, :, None, :], s[None, :, None, :]
        else:
            c, s = c[None, :, :], s[None, :, :]
        d_n = x.shape[-1] - d_rope
        xr = x[..., d_n:]
        xe, xo = xr[..., 0::2], xr[..., 1::2]
        yr = torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).reshape(*x.shape[:-1], d_rope)
        return yr if d_n == 0 else torch.cat((x[..., :d_n], yr), dim=-1)

    def ste_q64(x: torch.Tensor, kind: str) -> torch.Tensor:
        xq = x.detach().to(quant_dtype)
        if kind == "fp4":
            p, s = quantize_fp4_e2m1_e4m3(xq, group_size=cfg.fp4_group_size)
            dq = dequantize_fp4_e2m1_e4m3(p, s, group_size=cfg.fp4_group_size, out_dtype=quant_dtype).double()
        elif kind == "mxfp4":
            p, s = quantize_mxfp4_e2m1_ue8m0(xq, group_size=cfg.mxfp4_group_size)
            dq = dequantize_mxfp4_e2m1_ue8m0(p, s, group_size=cfg.mxfp4_group_size, out_dtype=quant_dtype).double()
        else:
            p, s = quantize_fp8_e4m3(xq, group_size=cfg.fp8_group_size)
            dq = dequantize_fp8_e4m3(p, s, group_size=cfg.fp8_group_size, out_dtype=quant_dtype).double()
        return x + (dq - x).detach()

    def idx_scores_sel64(
        q_i: torch.Tensor,
        k_i: torch.Tensor,
        w_i: torch.Tensor,
        sel_idx: torch.Tensor,
        sel_valid: torch.Tensor,
    ) -> torch.Tensor:
        b_i = torch.arange(B, device=dev)[:, None, None]
        k_sel = k_i[b_i, sel_idx]
        dots = torch.einsum("bshd,bspd->bshp", q_i, k_sel) * (cfg.d_idx**-0.5)
        sc = (F.relu(dots) * w_i.unsqueeze(-1)).sum(dim=2)
        return torch.where(sel_valid, sc, torch.zeros_like(sc))

    def unpack_taped(l_idx: int, n_kv: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw = tape.replay_int_tensor(f"L{l_idx}_csa2_topk_idx", device=dev, dtype=torch.int64)
        sv = raw < n_kv
        si = torch.where(sv, raw, torch.zeros_like(raw))
        return si, sv

    def run_layer64(
        l_idx: int,
        h_in: torch.Tensor,
        pos_t: torch.Tensor,
        swa_min: int,
        swa_base: int,
        c_glb: torch.Tensor | None = None,
        g_idx: torch.Tensor | None = None,
        g_val: torch.Tensor | None = None,
        g_scr: torch.Tensor | None = None,
        h_norm_pre: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pre = f"layers.{l_idx}"
        hn = h_norm_pre if h_norm_pre is not None else rms64(h_in, p64[f"{pre}.attn_norm_w"])
        q = F.linear(hn, p64[f"{pre}.q_proj.weight"]).view(B, h_in.shape[1], cfg.num_heads, cfg.d_c)
        q = rope64(q, pos_t, cos_m64, sin_m64, cfg.d_rope)
        swa = ste_q64(rope64(F.linear(hn, p64[f"{pre}.swa_kv_proj.weight"]), pos_t, cos_m64, sin_m64, cfg.d_rope), "fp8")
        ao = _fp64_csa2_combined_attention_oracle(
            q,
            swa,
            p64[f"{pre}.sink_logits"],
            pos_t,
            window_size=cfg.window_size,
            swa_min_pos=swa_min,
            swa_base_pos=swa_base,
            c_glb_t=c_glb,
            g_idx=g_idx,
            g_val=g_val,
            g_scr=g_scr,
            idx_bias_scale=cfg.idx_bias_scale,
        )
        h_mid = h_in + F.linear(ao.reshape(B, h_in.shape[1], cfg.num_heads * cfg.d_c), p64[f"{pre}.o_proj.weight"])
        hfn = rms64(h_mid, p64[f"{pre}.ffn_norm_w"])
        g_part, u_part = F.linear(hfn, p64[f"{pre}.ffn_gate_up.weight"]).chunk(2, dim=-1)
        return h_mid + F.linear(F.silu(g_part) * u_part, p64[f"{pre}.ffn_down.weight"])

    pos_all = torch.arange(S, device=dev, dtype=torch.int64)
    h = F.embedding(full_ids, p64["embed_tokens.weight"])

    for l_idx in model._pure_swa_idxs:
        h = run_layer64(l_idx, h, pos_all, 0, 0)

    for block_idxs in model._enc_blocks:
        src = block_idxs[0]
        pre = f"layers.{src}"
        hn = rms64(h, p64[f"{pre}.attn_norm_w"])
        n_pairs = S // 2
        paired = hn[:, : 2 * n_pairs].reshape(B, n_pairs, 2 * cfg.d_model)
        pair_pos = pos_all[1 : 2 * n_pairs : 2]
        c_deq = ste_q64(rope64(F.linear(paired, p64[f"{pre}.kv_compress_proj.weight"]), pair_pos, cos_m64, sin_m64, cfg.d_rope), "fp4")
        k_deq = ste_q64(rope64(F.linear(c_deq, p64[f"{pre}.idx_k_proj.weight"]), pair_pos, cos_i64, sin_i64, cfg.idx_rope_dim), "mxfp4")
        s_idx, s_val = unpack_taped(src, n_pairs)
        q_i = rope64(F.linear(hn, p64[f"{pre}.idx_q_proj.weight"]).view(B, S, cfg.num_idx_heads, cfg.d_idx), pos_all, cos_i64, sin_i64, cfg.idx_rope_dim)
        w_i = F.linear(hn, p64[f"{pre}.idx_w_proj.weight"])
        s_scr = idx_scores_sel64(q_i, k_deq, w_i, s_idx, s_val)
        h = run_layer64(src, h, pos_all, 0, 0, c_deq, s_idx, s_val, s_scr, h_norm_pre=hn)
        for l_idx in block_idxs[1:]:
            h = run_layer64(l_idx, h, pos_all, 0, 0, c_deq, s_idx, s_val, None)

    dec_src = model._dec_full_block[0]
    pre_d = f"layers.{dec_src}"
    h_enc_n = rms64(h, p64[f"{pre_d}.attn_norm_w"])
    c_dec = ste_q64(rope64(F.linear(h_enc_n, p64[f"{pre_d}.kv_proj.weight"]), pos_all, cos_m64, sin_m64, cfg.d_rope), "fp4")
    k_dec = ste_q64(rope64(F.linear(c_dec, p64[f"{pre_d}.idx_k_proj.weight"]), pos_all, cos_i64, sin_i64, cfg.idx_rope_dim), "mxfp4")

    h_dec = h[:, t_cut:]
    dec_pos = pos_all[t_cut:]
    S_dec = S - t_cut
    hdn = rms64(h_dec, p64[f"{pre_d}.attn_norm_w"])
    s_idx, s_val = unpack_taped(dec_src, S)
    q_i = rope64(F.linear(hdn, p64[f"{pre_d}.idx_q_proj.weight"]).view(B, S_dec, cfg.num_idx_heads, cfg.d_idx), dec_pos, cos_i64, sin_i64, cfg.idx_rope_dim)
    w_i = F.linear(hdn, p64[f"{pre_d}.idx_w_proj.weight"])
    s_scr = idx_scores_sel64(q_i, k_dec, w_i, s_idx, s_val)
    h_dec = run_layer64(dec_src, h_dec, dec_pos, t_cut, t_cut, c_dec, s_idx, s_val, s_scr, h_norm_pre=hdn)
    for l_idx in model._dec_full_block[1:]:
        h_dec = run_layer64(l_idx, h_dec, dec_pos, t_cut, t_cut, c_dec, s_idx, s_val, None)

    for block_idxs in model._dec_reindex_blocks:
        r_src = block_idxs[0]
        pre_r = f"layers.{r_src}"
        hrn = rms64(h_dec, p64[f"{pre_r}.attn_norm_w"])
        s_idx, s_val = unpack_taped(r_src, S)
        q_i = rope64(F.linear(hrn, p64[f"{pre_r}.idx_q_proj.weight"]).view(B, S_dec, cfg.num_idx_heads, cfg.d_idx), dec_pos, cos_i64, sin_i64, cfg.idx_rope_dim)
        w_i = F.linear(hrn, p64[f"{pre_r}.idx_w_proj.weight"])
        s_scr = idx_scores_sel64(q_i, k_dec, w_i, s_idx, s_val)
        h_dec = run_layer64(r_src, h_dec, dec_pos, t_cut, t_cut, c_dec, s_idx, s_val, s_scr, h_norm_pre=hrn)
        for l_idx in block_idxs[1:]:
            h_dec = run_layer64(l_idx, h_dec, dec_pos, t_cut, t_cut, c_dec, s_idx, s_val, None)

    roll_start = (prompt_len - 1) - t_cut
    h_fin = rms64(h_dec[:, roll_start : roll_start + G], p64["final_norm_w"])
    rollout_lp = F.log_softmax(F.linear(h_fin, p64["lm_head.weight"]), dim=-1)
    action_lp = torch.gather(rollout_lp, -1, full_ids[:, prompt_len:].unsqueeze(-1)).squeeze(-1)
    return action_lp, p64


def test_asymmetric_checkpoint_fp64_gradient_fidelity_all_components() -> None:
    """
    Verify `asymmetric_checkpoint` backward gradients match an independent FP64 reference (`cos > 0.999`)
    across Encoder, CED boundary, Indexer Q/K/W, Main Q/KV, SWA, attention sinks, and LM head.
    """
    dev = _device()
    cfg = CSA2Config.compact(window_size=10, top_k=4, hsi_block_size=4, hsi_top_blocks=4)
    B, prompt_len, G, keep_tokens = 2, 36, 8, 12
    gen = torch.Generator(device="cpu").manual_seed(55124)
    full_ids = torch.randint(0, cfg.vocab_size, (B, prompt_len + G), generator=gen).to(dev)
    adv = torch.randn(B, G, generator=gen, dtype=torch.float32).to(dev)

    # 1. Exact mathematical adjoint verification in FP32 (`asymmetric_checkpoint` vs independent FP64 > 0.99999)
    model32 = DeterministicCSA2Model(cfg, dtype=torch.float32, device=dev, seed=55123)
    model32.zero_grad(set_to_none=True)
    _, act_lp_32, tape_32 = model32.forward_rl_rollout(
        full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=True
    )
    (-(act_lp_32.float() * adv).mean()).backward()

    act_lp_64_32, p64_32 = _fp64_reference_forward_rollout(
        model32, full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, tape=tape_32, quant_dtype=torch.float32
    )
    names = list(p64_32.keys())
    grads_64_32 = torch.autograd.grad(-(act_lp_64_32 * adv.double()).mean(), [p64_32[n] for n in names], allow_unused=True)
    g64_32_map = dict(zip(names, grads_64_32, strict=True))

    # 2. BF16 `asymmetric_checkpoint` vs uncheckpointed BF16 (0 forward bit flips + cos > 0.999 on ALL params)
    #    and vs independent FP64 reference (cos > 0.999 on all continuous-path main weights)
    model16 = DeterministicCSA2Model(cfg, dtype=torch.bfloat16, device=dev, seed=55123)
    model16.zero_grad(set_to_none=True)
    _, act_lp_16, tape_16 = model16.forward_rl_rollout(
        full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=True
    )
    (-(act_lp_16.float() * adv).mean()).backward()
    g16_asym = {n: p.grad.clone() for n, p in model16.named_parameters() if p.grad is not None}

    model16.zero_grad(set_to_none=True)
    _, act_lp_16_unckpt, _ = model16.forward_rl_rollout(
        full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, use_asymmetric_ckpt=False
    )
    assert _bit_equal(act_lp_16.detach(), act_lp_16_unckpt.detach())
    (-(act_lp_16_unckpt.float() * adv).mean()).backward()
    g16_unckpt = {n: p.grad.clone() for n, p in model16.named_parameters() if p.grad is not None}

    act_lp_64_16, p64_16 = _fp64_reference_forward_rollout(
        model16, full_ids, prompt_len=prompt_len, keep_tokens=keep_tokens, tape=tape_16, quant_dtype=torch.bfloat16
    )
    grads_64_16 = torch.autograd.grad(-(act_lp_64_16 * adv.double()).mean(), [p64_16[n] for n in names], allow_unused=True)
    g64_16_map = dict(zip(names, grads_64_16, strict=True))

    dec_full_idx = model32._dec_full_block[0]
    dec_reidx_idx = model32._dec_reindex_blocks[0][0]
    enc_full_idx = model32._enc_blocks[0][0]
    enc_reuse_idx = model32._enc_blocks[0][1]
    dec_reuse_idx = model32._dec_reindex_blocks[0][1]

    checked_params = [
        "embed_tokens.weight",
        "layers.0.q_proj.weight",
        "layers.0.swa_kv_proj.weight",
        "layers.0.sink_logits",
        f"layers.{enc_full_idx}.kv_compress_proj.weight",
        f"layers.{enc_full_idx}.idx_k_proj.weight",
        f"layers.{enc_full_idx}.idx_q_proj.weight",
        f"layers.{enc_full_idx}.idx_w_proj.weight",
        f"layers.{enc_reuse_idx}.q_proj.weight",
        f"layers.{dec_full_idx}.kv_proj.weight",
        f"layers.{dec_full_idx}.idx_k_proj.weight",
        f"layers.{dec_full_idx}.idx_q_proj.weight",
        f"layers.{dec_full_idx}.sink_logits",
        f"layers.{dec_reidx_idx}.idx_q_proj.weight",
        f"layers.{dec_reidx_idx}.idx_w_proj.weight",
        f"layers.{dec_reidx_idx}.swa_kv_proj.weight",
        f"layers.{dec_reuse_idx}.o_proj.weight",
        "lm_head.weight",
    ]
    p32_map = dict(model32.named_parameters())
    for name in checked_params:
        g32 = p32_map[name].grad
        gr32 = g64_32_map[name]
        assert g32 is not None and gr32 is not None, f"Missing FP32 gradient on {name}"
        assert torch.isfinite(g32).all() and float(g32.float().norm().item()) > 0.0
        cos32 = _cosine(g32, gr32)
        assert math.isfinite(cos32) and cos32 > 0.99999, f"Low FP32->FP64 grad cosine on {name}: {cos32:.6f}"

        g16 = g16_asym[name]
        g16_ref = g16_unckpt[name]
        assert torch.isfinite(g16).all() and float(g16.float().norm().item()) > 0.0
        cos_ckpt = _cosine(g16, g16_ref)
        assert math.isfinite(cos_ckpt) and cos_ckpt > 0.999, f"Low BF16 ckpt vs unckpt cosine on {name}: {cos_ckpt:.6f}"

        if ".idx_" not in name:
            gr16 = g64_16_map[name]
            assert gr16 is not None
            cos16 = _cosine(g16, gr16)
            assert math.isfinite(cos16) and cos16 > 0.999, f"Low BF16->FP64 grad cosine on {name}: {cos16:.6f}"


def test_rope_batch_invariance_via_top_level_package() -> None:
    """Verify canonical RoPE through top-level `fleet_invariant_ops` matches bit-for-bit across batch sizes."""
    dev = _device()
    cos_t, sin_t = fio.build_rope_tables(64, 16, device=dev)
    x = torch.randn(4, 12, 4, 32, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(12, device=dev, dtype=torch.int64)
    y_b4 = fio.apply_canonical_rope(x, pos, cos_t, sin_t, d_rope=16, canonical=True)
    y_b1 = apply_canonical_rope(x[:1], pos, cos_t, sin_t, d_rope=16, canonical=True)
    assert _bit_equal(y_b4[:1], y_b1)
